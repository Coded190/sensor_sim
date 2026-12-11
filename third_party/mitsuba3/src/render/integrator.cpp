#include <mutex>
#include <atomic>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <drjit-core/jit.h>

#include <drjit/morton.h>
#include <mitsuba/core/fwd.h>
#include <mitsuba/core/profiler.h>
#include <mitsuba/core/progress.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/timer.h>
#include <mitsuba/core/util.h>
#include <mitsuba/core/fstream.h>
#include <nanothread/nanothread.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/sampler.h>
#include <mitsuba/render/sensor.h>
#include <mitsuba/render/spiral.h>
#include <nanothread/nanothread.h>

NAMESPACE_BEGIN(mitsuba)

// -----------------------------------------------------------------------------

MI_VARIANT Integrator<Float, Spectrum>::Integrator(const Properties &props)
    : JitObject<Integrator>(props.id()), m_stop(false) {
    m_timeout = props.get<ScalarFloat>("timeout", -1.f);

    // Disable direct visibility of emitters if needed
    m_hide_emitters = props.get<bool>("hide_emitters", false);
}

MI_VARIANT typename Integrator<Float, Spectrum>::TensorXf
Integrator<Float, Spectrum>::render(Scene *scene,
                                    uint32_t sensor_index,
                                    UInt32 seed,
                                    uint32_t spp,
                                    bool develop,
                                    bool evaluate) {
    if (sensor_index >= scene->sensors().size())
        Throw("Scene::render(): sensor index %i is out of bounds!", sensor_index);

    return render(scene, scene->sensors()[sensor_index].get(),
                  seed, spp, develop, evaluate);
}

MI_VARIANT typename Integrator<Float, Spectrum>::TensorXf
Integrator<Float, Spectrum>::render_forward(Scene* scene,
                                            void* /*params*/,
                                            Sensor *sensor,
                                            UInt32 seed,
                                            uint32_t spp) {
    auto forward_gradients = [&]() -> TensorXf {
        auto image = render(scene, sensor, seed, spp, true, false);
        dr::forward_to(image);
        return TensorXf(dr::grad(image.array()), 3, image.shape().data());
    };

    if constexpr (dr::is_jit_v<Float>) {
        // Recorded loops cannot be differentiated, so let's disable them
        dr::scoped_set_flag scope(JitFlag::LoopRecord, false);
        return forward_gradients();
    } else {
        return forward_gradients();
    }
}

MI_VARIANT void
Integrator<Float, Spectrum>::render_backward(Scene* scene,
                                             void* /*params */,
                                             const TensorXf& grad_in,
                                             Sensor* sensor,
                                             UInt32 seed,
                                             uint32_t spp) {
    auto backward_gradients = [&]() -> void {
        auto image = render(scene, sensor, seed, spp, true, false);
        dr::backward_from((image * grad_in).array());
    };

    if constexpr (dr::is_jit_v<Float>) {
        // Recorded loops cannot be differentiated, so let's disable them
        dr::scoped_set_flag scope(JitFlag::LoopRecord, false);
        backward_gradients();
    } else {
        backward_gradients();
    }
}

MI_VARIANT std::vector<std::string> Integrator<Float, Spectrum>::aov_names() const {
    return { };
}

MI_VARIANT void Integrator<Float, Spectrum>::cancel() {
    m_stop = true;
}

MI_VARIANT typename Integrator<Float, Spectrum>::PreliminaryIntersection3f
Integrator<Float, Spectrum>::skip_area_emitters(const Scene *scene,
                                                const Ray3f &ray,
                                                bool coherent,
                                                Mask active) const {
    struct LoopState {
        PreliminaryIntersection3f pi;
        Ray3f ray;
        Mask active;

        DRJIT_STRUCT(LoopState, pi, ray, active)
    };

    LoopState ls{ dr::zeros<PreliminaryIntersection3f>(), ray, active };

    dr::tie(ls) = dr::while_loop(
        dr::make_tuple(ls),
        [](const LoopState &ls) { return ls.active; },
        [&scene, coherent](LoopState &ls) {
            ls.pi = scene->ray_intersect_preliminary(ls.ray, coherent);
            ls.active &= ls.pi.is_valid() && (ls.pi.shape->emitter() != nullptr);
            SurfaceInteraction3f si = ls.pi.compute_surface_interaction(
                ls.ray, +RayFlags::Minimal, ls.active);
            ls.ray = si.spawn_ray(ls.ray.d);
        });

    return ls.pi;
}

// -----------------------------------------------------------------------------

MI_VARIANT SamplingIntegrator<Float, Spectrum>::SamplingIntegrator(const Properties &props)
    : Base(props) {

    m_block_size = props.get<uint32_t>("block_size", 0);

    // If a block size is specified, ensure that it is a power of two
    uint32_t block_size = math::round_to_power_of_two(m_block_size);
    if (m_block_size > 0 && block_size != m_block_size) {
        Log(Warn, "Setting block size from %i to next higher power of two: %i", m_block_size,
            block_size);
        m_block_size = block_size;
    }

    m_reuse_graph = props.get<bool>("reuse_graph", false);
    if (m_reuse_graph)
        Log(Info, "event=reuse_graph_ctor enabled=1");
    m_samples_per_pass = props.get<uint32_t>("samples_per_pass", (uint32_t) -1);
    if (m_samples_per_pass != (uint32_t) -1) {
        Log(Warn, "The 'samples_per_pass' is deprecated, as a poor choice of "
                  "this parameter can have a detrimental effect on performance. "
                  "Please leave it undefined; Mitsuba will then automatically "
                  "choose the necessary number of passes.");
    }
}

MI_VARIANT SamplingIntegrator<Float, Spectrum>::~SamplingIntegrator() {
    clear_recorded_graph();
}

MI_VARIANT void SamplingIntegrator<Float, Spectrum>::clear_recorded_graph() {
    if (m_graph_recording) {
        jit_freeze_destroy(static_cast<Recording *>(m_graph_recording));
        m_graph_recording = nullptr;
    }
    m_graph_inputs = 0;
    for (uint32_t index : m_graph_input_indices)
        jit_var_dec_ref(index);
    m_graph_input_indices.clear();
    m_graph_outputs = 0;
    m_graph_scene = nullptr;
}

MI_VARIANT std::vector<uint32_t>
SamplingIntegrator<Float, Spectrum>::graph_inputs(const Scene *scene,
                                                  const Sensor *sensor) const {
    struct Collected {
        std::vector<uint32_t> indices;
        std::vector<std::pair<std::string, std::string>> domains;
    } collected;

    auto callback = [](void *payload, uint64_t index, const char *variant,
                       const char *domain) {
        auto *out = static_cast<Collected *>(payload);
        if (variant && variant[0] && domain && domain[0]) {
            bool known = false;
            for (const auto &item : out->domains) {
                if (item.first == variant && item.second == domain) {
                    known = true;
                    break;
                }
            }
            if (!known)
                out->domains.emplace_back(variant, domain);
        }
        uint32_t jit_index = (uint32_t) index;
        if (!jit_index)
            return;
        VarState state = jit_var_state(jit_index);
        if (state == VarState::Literal || state == VarState::Undefined ||
            state == VarState::Invalid)
            return;
        out->indices.push_back(jit_index);
    };

    dr::scoped_set_flag traversal(JitFlag::EnableObjectTraversal, true);
    if (scene)
        scene->traverse_1_cb_ro(&collected, callback);
    if (sensor)
        sensor->traverse_1_cb_ro(&collected, callback);

    // Spectral film conversion reads the global CIE 1931 tables (95 samples).
    // Those arrays are not part of the scene, so a frozen kernel rejects them
    // unless they are listed as inputs.
    if constexpr (is_spectral_v<Spectrum> && dr::is_cuda_v<Float>) {
        auto tables = detail::get_color_space_tables<dr::CUDAArray<float>>();
        for (size_t channel = 0; channel < 3; ++channel) {
            callback(&collected, tables.xyz[channel].index(), "", "");
            callback(&collected, tables.srgb[channel].index(), "", "");
        }
        callback(&collected, tables.d65.index(), "", "");
    }

    std::unordered_set<const void *> seen;
    if (scene)
        seen.insert(scene);
    if (sensor)
        seen.insert(sensor);
    for (const auto &domain : collected.domains) {
        uint32_t bound = jit_registry_id_bound(domain.first.c_str(),
                                               domain.second.c_str());
        std::vector<void *> pointers(bound, nullptr);
        jit_registry_get_pointers(domain.first.c_str(), domain.second.c_str(),
                                  pointers.data());
        for (void *pointer : pointers) {
            if (!pointer || !seen.insert(pointer).second)
                continue;
            static_cast<const drjit::TraversableBase *>(pointer)
                ->traverse_1_cb_ro(&collected, callback);
        }
    }

    std::vector<uint32_t> unique;
    unique.reserve(collected.indices.size());
    std::unordered_set<uint32_t> used;
    for (uint32_t index : collected.indices) {
        if (used.insert(index).second)
            unique.push_back(index);
    }

    bool scheduled = false;
    for (uint32_t index : unique)
        scheduled |= (bool) jit_var_schedule(index);
    if (scheduled)
        jit_eval();

    std::vector<uint32_t> ready;
    ready.reserve(unique.size());
    for (uint32_t index : unique) {
        if (jit_var_state(index) == VarState::Evaluated)
            ready.push_back(index);
    }
    return ready;
}

MI_VARIANT bool SamplingIntegrator<Float, Spectrum>::replay_recorded_graph(
    const Scene *scene, const Sensor *sensor, const UInt32 &seed,
    uint32_t width, uint32_t height, uint32_t spp, uint32_t channels,
    TensorXf &result) {
    if (!m_graph_recording)
        return false;
    if (m_graph_scene != scene || m_graph_width != width ||
        m_graph_height != height || m_graph_spp != spp ||
        m_graph_channels != channels) {
        clear_recorded_graph();
        return false;
    }

    if (m_graph_input_indices.size() != m_graph_inputs || m_graph_outputs != 1 ||
        m_graph_ndim == 0 || m_graph_ndim > 4) {
        Log(Info, "event=graph_retrace reason=input_count inputs=%zu expected=%u outputs=%u",
            m_graph_input_indices.size(), m_graph_inputs, m_graph_outputs);
        clear_recorded_graph();
        return false;
    }

    // Bind this call's seed in place of the recorded one. Without this, every
    // replay repeats the Monte Carlo noise of the call that recorded the graph.
    if constexpr (dr::is_jit_v<Float>) {
        uint32_t &slot = m_graph_input_indices.back();
        if (jit_var_size(slot) != jit_var_size(seed.index())) {
            Log(Info, "event=graph_retrace reason=seed_size");
            clear_recorded_graph();
            return false;
        }
        jit_var_inc_ref(seed.index());
        jit_var_dec_ref(slot);
        slot = seed.index();
    } else {
        DRJIT_MARK_USED(seed);
    }

    auto *recording = static_cast<Recording *>(m_graph_recording);
    if (!jit_freeze_dry_run(recording, m_graph_input_indices.data())) {
        Log(Info, "event=graph_retrace reason=dry_run");
        clear_recorded_graph();
        return false;
    }

    Timer timer;
    std::vector<uint32_t> outputs(m_graph_outputs, 0);
    jit_freeze_replay(recording, m_graph_input_indices.data(), outputs.data());
    if (m_graph_outputs != 1 || m_graph_ndim == 0 || m_graph_ndim > 4) {
        for (uint32_t index : outputs)
            jit_var_dec_ref(index);
        Log(Info, "event=graph_retrace reason=output_layout outputs=%u",
            m_graph_outputs);
        clear_recorded_graph();
        return false;
    }

    if constexpr (!dr::is_jit_v<Float>) {
        for (uint32_t index : outputs)
            jit_var_dec_ref(index);
        DRJIT_MARK_USED(timer);
        return false;
    } else {
        Float values;
        if constexpr (dr::is_diff_v<Float>) {
            // The replayed index is a JIT variable. Attach it without
            // treating that raw index as an AD reference.
            uint64_t attached = ad_var_new(outputs[0]);
            jit_var_dec_ref(outputs[0]);
            values = Float::steal(attached);
        } else {
            values = Float::steal(outputs[0]);
        }
        for (size_t i = 1; i < outputs.size(); ++i)
            jit_var_dec_ref(outputs[i]);
        result = TensorXf(std::move(values), m_graph_ndim, m_graph_shape);
        dr::sync_thread();
        Log(Info, "event=graph_replay render_seconds=%.4f",
            (float) timer.value() / 1000.f);
        return true;
    }
}

MI_VARIANT typename SamplingIntegrator<Float, Spectrum>::TensorXf
SamplingIntegrator<Float, Spectrum>::render(Scene *scene,
                                            Sensor *sensor,
                                            UInt32 seed,
                                            uint32_t spp,
                                            bool develop,
                                            bool evaluate) {
    ScopedPhase sp(ProfilerPhase::Render);
    m_stop = false;

    // Render on a larger film if the 'high quality edges' feature is enabled
    Film *film = sensor->film();
    ScalarVector2u film_size = film->crop_size();
    if (film->sample_border())
        film_size += 2 * film->rfilter()->border_size();

    // Potentially adjust the number of samples per pixel if spp != 0
    Sampler *sampler = sensor->sampler();
    if (spp)
        sampler->set_sample_count(spp);
    spp = sampler->sample_count();

    uint32_t spp_per_pass = (m_samples_per_pass == (uint32_t) -1)
                                    ? spp
                                    : std::min(m_samples_per_pass, spp);

    if ((spp % spp_per_pass) != 0)
        Throw("sample_count (%d) must be a multiple of spp_per_pass (%d).",
              spp, spp_per_pass);

    uint32_t n_passes = spp / spp_per_pass;

    // Determine output channels and prepare the film with this information
    size_t n_channels = film->prepare(aov_names());

    // Start the render timer (used for timeouts & log messages)
    m_render_timer.reset();

    TensorXf result;
    if constexpr (!dr::is_jit_v<Float>) {
        // Render on the CPU using a spiral pattern
        uint32_t n_threads = (uint32_t) (pool_size() + 1);

        Log(Info, "Starting render job (%ux%u, %u sample%s,%s %u thread%s)",
            film_size.x(), film_size.y(), spp, spp == 1 ? "" : "s",
            n_passes > 1 ? tfm::format(" %u passes,", n_passes) : "", n_threads,
            n_threads == 1 ? "" : "s");

        if (m_timeout > 0.f)
            Log(Info, "Timeout specified: %.2f seconds.", m_timeout);

        // If no block size was specified, find size that is good for parallelization
        uint32_t block_size = m_block_size;
        if (block_size == 0) {
            block_size = MI_BLOCK_SIZE; // 32x32
            while (true) {
                // Ensure that there is a block for every thread
                if (block_size == 1 || dr::prod((film_size + block_size - 1) /
                                                 block_size) >= n_threads)
                    break;
                block_size /= 2;
            }
        }

        Spiral spiral(film_size, film->crop_offset(), block_size, n_passes);

        std::mutex mutex;
        ref<ProgressReporter> progress;
        Logger* logger = mitsuba::logger();
        if (logger && Info >= logger->log_level())
            progress = new ProgressReporter("Rendering");

        // Total number of blocks to be handled, including multiple passes.
        uint32_t total_blocks = spiral.block_count() * n_passes,
                 blocks_done = 0;

        // Grain size for parallelization
        uint32_t grain_size = std::max(total_blocks / (4 * n_threads), 1u);

        // Avoid overlaps in RNG seeding RNG when a seed is manually specified
        seed *= dr::prod(film_size);

        dr::parallel_for(
            dr::blocked_range<uint32_t>(0, total_blocks, grain_size),
            [&](const dr::blocked_range<uint32_t> &range) {
                // Fork a non-overlapping sampler for the current worker
                ref<Sampler> sampler = sensor->sampler()->fork();

                ref<ImageBlock> block = film->create_block(
                    ScalarVector2u(block_size) /* size */,
                    false /* normalize */,
                    true /* border */);

                std::unique_ptr<Float[]> aovs(new Float[n_channels]);

                // Render up to 'grain_size' image blocks
                for (uint32_t i = range.begin();
                     i != range.end() && !should_stop(); ++i) {
                    auto [offset, size, block_id] = spiral.next_block();
                    Assert(dr::prod(size) != 0);

                    if (film->sample_border())
                        offset -= film->rfilter()->border_size();

                    block->set_size(size);
                    block->set_offset(offset);

                    render_block(scene, sensor, sampler, block, aovs.get(),
                                 spp_per_pass, seed, block_id, block_size);

                    film->put_block(block);

                    /* Critical section: update progress bar */
                    if (progress) {
                        std::lock_guard<std::mutex> lock(mutex);
                        blocks_done++;
                        progress->update(blocks_done / (float) total_blocks);
                    }
                }
            }
        );

        if (develop)
            result = film->develop();
    } else {
        size_t wavefront_size = (size_t) film_size.x() *
                                (size_t) film_size.y() * (size_t) spp_per_pass,
               wavefront_size_limit = 0xffffffffu;

        if (wavefront_size > wavefront_size_limit) {
            spp_per_pass /=
                (uint32_t)((wavefront_size + wavefront_size_limit - 1) /
                           wavefront_size_limit);
            n_passes       = spp / spp_per_pass;
            wavefront_size = (size_t) film_size.x() * (size_t) film_size.y() *
                             (size_t) spp_per_pass;

            Log(Warn,
                "The requested rendering task involves %zu Monte Carlo "
                "samples, which exceeds the upper limit of 2^32 = 4294967296 "
                "for this variant. Mitsuba will instead split the rendering "
                "task into %zu smaller passes to avoid exceeding the limits.",
                wavefront_size, n_passes);
        }

        dr::sync_thread(); // Separate from scene initialization (for timings)

        Log(Info, "Starting render job (%ux%u, %u sample%s%s)",
            film_size.x(), film_size.y(), spp, spp == 1 ? "" : "s",
            n_passes > 1 ? tfm::format(", %u passes", n_passes) : "");

        if (n_passes > 1 && !evaluate) {
            Log(Warn, "render(): forcing 'evaluate=true' since multi-pass "
                      "rendering was requested.");
            evaluate = true;
        }

        // Records the kernel launches inside this scope. The destructor aborts
        // the recording if render_sample throws before jit_freeze_stop.
        struct GraphRecord {
            JitBackend backend = JitBackend::None;
            bool active = false;
            std::vector<uint32_t> inputs;
            Timer timer;
            ~GraphRecord() {
                if (active)
                    jit_freeze_abort(backend);
            }
        } graph_record;

        if constexpr (dr::is_jit_v<Float>) {
            // mi.render() asks for a symbolic tensor (evaluate=false) and
            // launches the kernel afterwards. The freeze window has to include
            // that launch, so a reuse_graph render evaluates inside this call.
            if (m_reuse_graph && n_passes == 1 && develop && !evaluate) {
                Log(Info, "event=reuse_graph force_evaluate=1");
                evaluate = true;
            }
            if (m_reuse_graph)
                Log(Info,
                    "event=reuse_graph enabled=1 passes=%u evaluate=%d develop=%d",
                    n_passes, (int) evaluate, (int) develop);
            if (m_reuse_graph && n_passes == 1 && evaluate && develop) {
                // Evaluate the seed before the freeze window opens. The
                // sampler would otherwise write it to memory inside the
                // window, which fixes its value in the recording.
                dr::make_opaque(seed);
                TensorXf replayed;
                if (replay_recorded_graph(scene, sensor, seed, film_size.x(),
                                          film_size.y(), spp,
                                          (uint32_t) n_channels, replayed)) {
                    Log(Info, "Rendering finished. (took %s)",
                        util::time_string((float) m_render_timer.value(), true));
                    return replayed;
                }
                graph_record.inputs = graph_inputs(scene, sensor);
                graph_record.inputs.push_back(seed.index());
                graph_record.backend = dr::backend_v<Float>;
                jit_freeze_start(graph_record.backend,
                                 graph_record.inputs.empty() ? nullptr
                                                             : graph_record.inputs.data(),
                                 (uint32_t) graph_record.inputs.size());
                graph_record.active = true;
            }
        }

        // Inform the sampler about the passes (needed in vectorized modes)
        sampler->set_samples_per_wavefront(spp_per_pass);

        // Seed the underlying random number generators, if applicable
        sampler->seed(seed, (uint32_t) wavefront_size);

        // Allocate a large image block that will receive the entire rendering
        ref<ImageBlock> block = film->create_block();
        block->set_offset(film->crop_offset());

        // Only use the ImageBlock coalescing feature when rendering enough samples
        block->set_coalesce(block->coalesce() && spp_per_pass >= 4);

        // Compute discrete sample position
        UInt32 idx = dr::arange<UInt32>((uint32_t) wavefront_size);

        // Try to avoid a division by an unknown constant if we can help it
        uint32_t log_spp_per_pass = dr::log2i(spp_per_pass);
        if ((1u << log_spp_per_pass) == spp_per_pass)
            idx >>= dr::opaque<UInt32>(log_spp_per_pass);
        else
            idx /= dr::opaque<UInt32>(spp_per_pass);

        // Compute the position on the image plane
        Vector2i pos;
        pos.y() = idx / film_size[0];
        pos.x() = dr::fnmadd(film_size[0], pos.y(), idx);

        if (film->sample_border())
            pos -= film->rfilter()->border_size();

        pos += film->crop_offset();

        // Scale factor that will be applied to ray differentials
        ScalarFloat diff_scale_factor = dr::rsqrt((ScalarFloat) spp);

        Timer timer;
        std::unique_ptr<Float[]> aovs(new Float[n_channels]);

        // Potentially render multiple passes
        for (size_t i = 0; i < n_passes; i++) {
            render_sample(scene, sensor, sampler, block, aovs.get(), pos,
                          diff_scale_factor);

            if (n_passes > 1) {
                sampler->advance(); // Will trigger a kernel launch of size 1
                sampler->schedule_state();
                dr::eval(block->tensor());
            }
        }

        film->put_block(block);

        if (n_passes == 1 && jit_flag(JitFlag::VCallRecord) &&
            jit_flag(JitFlag::LoopRecord)) {
            Log(Info, "Computation graph recorded. (took %s)",
                util::time_string((float) timer.reset(), true));
        }

        if (develop) {
            result = film->develop();
            dr::schedule(result);
        } else {
            film->schedule_storage();
        }

        if (evaluate) {
            dr::eval();

            if (n_passes == 1 && jit_flag(JitFlag::VCallRecord) &&
                jit_flag(JitFlag::LoopRecord)) {
                Log(Info, "Code generation finished. (took %s)",
                    util::time_string((float) timer.value(), true));

                /* Separate computation graph recording from the actual
                   rendering time in single-pass mode */
                m_render_timer.reset();
            }

            dr::sync_thread();
        }

        if (graph_record.active) {
            float record_seconds = (float) graph_record.timer.value();
            graph_record.active = false;
            std::vector<uint32_t> raw_outputs;
            dr::traverse_1_fn_ro(
                result, &raw_outputs,
                [](void *payload, uint64_t index, const char *, const char *) {
                    uint32_t jit_index = (uint32_t) index;
                    if (jit_index &&
                        jit_var_state(jit_index) == VarState::Evaluated) {
                        static_cast<std::vector<uint32_t> *>(payload)
                            ->push_back(jit_index);
                    }
                });
            std::vector<uint32_t> outputs;
            std::unordered_set<uint32_t> seen_outputs;
            for (uint32_t index : raw_outputs) {
                if (seen_outputs.insert(index).second)
                    outputs.push_back(index);
            }
            try {
                m_graph_recording = jit_freeze_stop(
                    graph_record.backend, outputs.data(),
                    (uint32_t) outputs.size());
            } catch (const std::exception &error) {
                clear_recorded_graph();
                Log(Warn, "event=graph_retrace reason=stop detail=%s",
                    error.what());
                throw;
            }
            for (uint32_t index : m_graph_input_indices)
                jit_var_dec_ref(index);
            m_graph_input_indices = graph_record.inputs;
            for (uint32_t index : m_graph_input_indices)
                jit_var_inc_ref(index);
            m_graph_inputs = (uint32_t) m_graph_input_indices.size();
            m_graph_outputs = (uint32_t) outputs.size();
            m_graph_ndim = (uint32_t) std::min<size_t>(result.shape().size(), 4);
            for (uint32_t axis = 0; axis < m_graph_ndim; ++axis)
                m_graph_shape[axis] = result.shape()[axis];
            m_graph_width = film_size.x();
            m_graph_height = film_size.y();
            m_graph_spp = spp;
            m_graph_channels = (uint32_t) n_channels;
            m_graph_scene = scene;
            Log(Info,
                "event=graph_record render_seconds=%.4f inputs=%u outputs=%u",
                record_seconds / 1000.f, m_graph_inputs, m_graph_outputs);
        }
    }

    if (!m_stop && (evaluate || !dr::is_jit_v<Float>))
        Log(Info, "Rendering finished. (took %s)",
            util::time_string((float) m_render_timer.value(), true));

    return result;
}

MI_VARIANT void SamplingIntegrator<Float, Spectrum>::render_block(const Scene *scene,
                                                                   const Sensor *sensor,
                                                                   Sampler *sampler,
                                                                   ImageBlock *block,
                                                                   Float *aovs,
                                                                   uint32_t sample_count,
                                                                   UInt32 seed,
                                                                   uint32_t block_id,
                                                                   uint32_t block_size) const {

    if constexpr (!dr::is_array_v<Float>) {
        uint32_t pixel_count = block_size * block_size;

        // Avoid overlaps in RNG seeding RNG when a seed is manually specified
        seed += block_id * pixel_count;

        // Scale down ray differentials when tracing multiple rays per pixel
        Float diff_scale_factor = dr::rsqrt((Float) sample_count);

        // Clear block (it's being reused)
        block->clear();

        for (uint32_t i = 0; i < pixel_count && !should_stop(); ++i) {
            sampler->seed(seed + i);

            Point2u pos = dr::morton_decode<Point2u>(i);
            if (dr::any(pos >= block->size()))
                continue;

            Point2f pos_f = Point2f(Point2i(pos) + block->offset());
            for (uint32_t j = 0; j < sample_count && !should_stop(); ++j) {
                render_sample(scene, sensor, sampler, block, aovs, pos_f,
                              diff_scale_factor);
                sampler->advance();
            }
        }
    } else {
        DRJIT_MARK_USED(scene);
        DRJIT_MARK_USED(sensor);
        DRJIT_MARK_USED(sampler);
        DRJIT_MARK_USED(block);
        DRJIT_MARK_USED(aovs);
        DRJIT_MARK_USED(sample_count);
        DRJIT_MARK_USED(seed);
        DRJIT_MARK_USED(block_id);
        DRJIT_MARK_USED(block_size);
        Throw("Not implemented for JIT arrays.");
    }
}

MI_VARIANT void
SamplingIntegrator<Float, Spectrum>::render_sample(const Scene *scene,
                                                   const Sensor *sensor,
                                                   Sampler *sampler,
                                                   ImageBlock *block,
                                                   Float *aovs,
                                                   const Vector2f &pos,
                                                   ScalarFloat diff_scale_factor,
                                                   Mask active) const {
    const Film *film = sensor->film();
    const bool has_alpha = has_flag(film->flags(), FilmFlags::Alpha);
    const bool box_filter = film->rfilter()->is_box_filter();

    ScalarVector2f scale = 1.f / ScalarVector2f(film->crop_size()),
                   offset = -ScalarVector2f(film->crop_offset()) * scale;

    Vector2f sample_pos   = pos + sampler->next_2d(active),
             adjusted_pos = dr::fmadd(sample_pos, scale, offset);

    Point2f aperture_sample(.5f);
    if (sensor->needs_aperture_sample())
        aperture_sample = sampler->next_2d(active);

    Float time = sensor->shutter_open();
    if (sensor->shutter_open_time() > 0.f)
        time += sampler->next_1d(active) * sensor->shutter_open_time();

    Float wavelength_sample = 0.f;
    if constexpr (is_spectral_v<Spectrum>)
        wavelength_sample = sampler->next_1d(active);

    auto [ray, ray_weight] = sensor->sample_ray_differential(
        time, wavelength_sample, adjusted_pos, aperture_sample);

    if (ray.has_differentials)
        ray.scale_differential(diff_scale_factor);

    const Medium *medium = sensor->medium();

    auto [spec, valid] = sample(scene, sampler, ray, medium,
               aovs + (has_alpha ? 5 : 4) /* skip R,G,B,[A],W */, active);

    UnpolarizedSpectrum spec_u = unpolarized_spectrum(ray_weight * spec);

    if (unlikely(has_flag(film->flags(), FilmFlags::Special))) {
        film->prepare_sample(spec_u, ray.wavelengths, aovs,
                             /*weight*/ 1.f,
                             /*alpha */ dr::select(valid, Float(1.f), Float(0.f)),
                             valid);
    } else {
        Color3f rgb;
        if constexpr (is_spectral_v<Spectrum>)
            rgb = spectrum_to_srgb(spec_u, ray.wavelengths, active);
        else if constexpr (is_monochromatic_v<Spectrum>)
            rgb = spec_u.x();
        else
            rgb = spec_u;

        aovs[0] = rgb.x();
        aovs[1] = rgb.y();
        aovs[2] = rgb.z();

        if (likely(has_alpha)) {
            aovs[3] = dr::select(valid, Float(1.f), Float(0.f));
            aovs[4] = 1.f;
        } else {
            aovs[3] = 1.f;
        }
    }

    // With box filter, ignore random offset to prevent numerical instabilities
    block->put(box_filter ? pos : sample_pos, aovs, active);
}

MI_VARIANT std::pair<Spectrum, typename SamplingIntegrator<Float, Spectrum>::Mask>
SamplingIntegrator<Float, Spectrum>::sample(const Scene * /* scene */,
                                            Sampler * /* sampler */,
                                            const RayDifferential3f & /* ray */,
                                            const Medium * /* medium */,
                                            Float * /* aovs */,
                                            Mask /* active */) const {
    NotImplementedError("sample");
}

// -----------------------------------------------------------------------------

MI_VARIANT MonteCarloIntegrator<Float, Spectrum>::MonteCarloIntegrator(const Properties &props)
    : Base(props) {
    /*  Longest visualized path depth (``-1 = infinite``). A value of \c 1 will
        visualize only directly visible light sources. \c 2 will lead to
        single-bounce (direct-only) illumination, and so on. */
    int max_depth = props.get<int>("max_depth", -1);
    if (max_depth < 0 && max_depth != -1)
        Throw("\"max_depth\" must be set to -1 (infinite) or a value >= 0");

    m_max_depth = (uint32_t) max_depth; // This maps -1 to 2^32-1 bounces

    // Depth to begin using russian roulette
    int rr_depth = props.get<int>("rr_depth", 5);
    if (rr_depth <= 0)
        Throw("\"rr_depth\" must be set to a value greater than zero!");

    m_rr_depth = (uint32_t) rr_depth;
}

MI_VARIANT MonteCarloIntegrator<Float, Spectrum>::~MonteCarloIntegrator() { }

// -----------------------------------------------------------------------------

MI_VARIANT AdjointIntegrator<Float, Spectrum>::AdjointIntegrator(const Properties &props)
    : Base(props) {

    m_samples_per_pass = props.get<uint32_t>("samples_per_pass", (uint32_t) -1);

    m_rr_depth = props.get<int>("rr_depth", 5);
    if (m_rr_depth <= 0)
        Throw("\"rr_depth\" must be set to a value greater than zero!");

    m_max_depth = props.get<int>("max_depth", -1);
    if (m_max_depth < 0 && m_max_depth != -1)
        Throw("\"max_depth\" must be set to -1 (infinite) or a value >= 0");
}

MI_VARIANT AdjointIntegrator<Float, Spectrum>::~AdjointIntegrator() { }

MI_VARIANT typename AdjointIntegrator<Float, Spectrum>::TensorXf
AdjointIntegrator<Float, Spectrum>::render(Scene *scene,
                                           Sensor *sensor,
                                           UInt32 seed,
                                           uint32_t spp,
                                           bool develop,
                                           bool evaluate) {
    ScopedPhase sp(ProfilerPhase::Render);
    m_stop = false;

    Film *film = sensor->film();
    ScalarVector2u film_size = film->size(),
                   crop_size = film->crop_size();

    // Potentially adjust the number of samples per pixel if spp != 0
    Sampler *sampler = sensor->sampler();
    if (spp)
        sampler->set_sample_count(spp);
    spp = sampler->sample_count();

    // Figure out how to divide up samples into passes, if needed
    uint32_t spp_per_pass = (m_samples_per_pass == (uint32_t) -1)
                                ? spp
                                : std::min(m_samples_per_pass, spp);

    if ((spp % spp_per_pass) != 0)
        Throw("sample_count (%d) must be a multiple of samples_per_pass (%d).",
              spp, spp_per_pass);

    uint32_t n_passes = spp / spp_per_pass;

    size_t samples_per_pass =
        (size_t) film_size.x() * (size_t) film_size.y() * (size_t) spp_per_pass;

    std::vector<std::string> aovs = aov_names();
    if (!aovs.empty())
        Throw("AOVs are not supported in the AdjointIntegrator!");
    film->prepare(aovs);

    // Special case: no emitters present in the scene.
    if (unlikely(scene->emitters().empty())) {
        Log(Info, "Rendering finished (no emitters found, returning black image).");
        TensorXf result;
        if (develop) {
            result = film->develop();
            dr::schedule(result);
        } else {
            film->schedule_storage();
        }
        return result;
    }

    ScalarFloat sample_scale =
        dr::prod(crop_size) / ScalarFloat((size_t) spp * (size_t) dr::prod(film_size));

    TensorXf result;
    if constexpr (!dr::is_jit_v<Float>) {
        size_t n_threads = pool_size() + 1;

        Log(Info, "Starting render job (%ux%u, %u sample%s,%s %u thread%s)",
            crop_size.x(), crop_size.y(), spp, spp == 1 ? "" : "s",
            n_passes > 1 ? tfm::format(" %d passes,", n_passes) : "", n_threads,
            n_threads == 1 ? "" : "s");

        if (m_timeout > 0.f)
            Log(Info, "Timeout specified: %.2f seconds.", m_timeout);

        // Split up all samples between threads
        size_t grain_size =
            std::max(samples_per_pass / (4 * n_threads), (size_t) 1);

        std::mutex mutex;
        ref<ProgressReporter> progress = new ProgressReporter("Rendering");

        size_t total_samples = samples_per_pass * n_passes;

        seed *= (uint32_t) (total_samples / grain_size);
        std::atomic<size_t> samples_done(0);

        // Start the render timer (used for timeouts & log messages)
        m_render_timer.reset();

        dr::parallel_for(
            dr::blocked_range<size_t>(0, total_samples, grain_size),
            [&](const dr::blocked_range<size_t> &range) {

                // Fork a non-overlapping sampler for the current worker
                ref<Sampler> sampler = sensor->sampler()->clone();

                ref<ImageBlock> block = film->create_block(
                    ScalarVector2u(0) /* use crop size */,
                    true /* normalize */,
                    false /* border */);

                block->set_offset(film->crop_offset());

                // Clear block (it's being reused)
                block->clear();

                sampler->seed(seed +
                              (uint32_t) range.begin() / (uint32_t) grain_size);

                size_t ctr = 0;
                for (auto i = range.begin(); i != range.end() && !should_stop(); ++i) {
                    sample(scene, sensor, sampler, block, sample_scale);
                    sampler->advance();

                    ctr++;
                    if (ctr > 10000) {
                        std::lock_guard<std::mutex> lock(mutex);
                        samples_done += ctr;
                        ctr = 0;
                        progress->update(samples_done / (ScalarFloat) total_samples);
                    }
                }
                total_samples += ctr;

                // When all samples are done for this range, commit to the film
                /* locked */ {
                    std::lock_guard<std::mutex> lock(mutex);
                    progress->update(samples_done / (ScalarFloat) total_samples);
                    film->put_block(block);
                }
            }
        );

        if (develop)
            result = film->develop();
    } else {
        if (n_passes > 1 && !evaluate) {
            Log(Warn, "render(): forcing 'evaluate=true' since multi-pass "
                      "rendering was requested.");
            evaluate = true;
        }

        constexpr size_t wavefront_size_limit = 0xffffffffu;
        if (samples_per_pass > wavefront_size_limit) {
            spp_per_pass /=
                (uint32_t)((samples_per_pass + wavefront_size_limit - 1) /
                           wavefront_size_limit);
            n_passes = spp / spp_per_pass;
            samples_per_pass = (size_t) film_size.x() * (size_t) film_size.y() *
                               (size_t) spp_per_pass;

            Log(Warn,
                "The requested rendering task involves %zu Monte Carlo "
                "samples, which exceeds the upper limit of 2^32 = 4294967296 "
                "for this variant. Mitsuba will instead split the rendering "
                "task into %zu smaller passes to avoid exceeding the limits.",
                samples_per_pass, n_passes);
        }

        Log(Info, "Starting render job (%ux%u, %u sample%s%s)",
            crop_size.x(), crop_size.y(), spp, spp == 1 ? "" : "s",
            n_passes > 1 ? tfm::format(", %u passes", n_passes) : "");

        // Inform the sampler about the passes (needed in vectorized modes)
        sampler->set_samples_per_wavefront(spp_per_pass);

        // Seed the underlying random number generators, if applicable
        sampler->seed(seed, (uint32_t) samples_per_pass);

        ref<ImageBlock> block = film->create_block(
            ScalarVector2u(0) /* use crop size */,
            true /* normalize */,
            false /* border */);

        block->set_offset(film->crop_offset());

        /* Disable coalescing of atomic writes performed within the ImageBlock
           (they are highly irregular in any particle tracing-based method) */
        block->set_coalesce(false);

        Timer timer;
        for (size_t i = 0; i < n_passes; i++) {
            sample(scene, sensor, sampler, block, sample_scale);

            if (n_passes > 1) {
                sampler->advance(); // Will trigger a kernel launch of size 1
                sampler->schedule_state();
                dr::eval(block->tensor());
            }
        }

        film->put_block(block);

        if (develop) {
            result = film->develop();
            dr::schedule(result);
        } else {
            film->schedule_storage();
        }

        if (evaluate) {
            dr::eval();

            if (n_passes == 1 && jit_flag(JitFlag::VCallRecord) &&
                jit_flag(JitFlag::LoopRecord)) {
                Log(Info, "Code generation finished. (took %s)",
                    util::time_string((float) timer.value(), true));

                /* Separate computation graph recording from the actual
                   rendering time in single-pass mode */
                m_render_timer.reset();
            }

            dr::sync_thread();
        }
    }

    if (!m_stop && (evaluate || !dr::is_jit_v<Float>))
        Log(Info, "Rendering finished. (took %s)",
            util::time_string((float) m_render_timer.value(), true));

    return result;
}

// -----------------------------------------------------------------------------

MI_INSTANTIATE_CLASS(Integrator)
MI_INSTANTIATE_CLASS(SamplingIntegrator)
MI_INSTANTIATE_CLASS(MonteCarloIntegrator)
MI_INSTANTIATE_CLASS(AdjointIntegrator)

NAMESPACE_END(mitsuba)
