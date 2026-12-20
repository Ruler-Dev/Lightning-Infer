# Recurrent-depth loop bridge kernels (4-stream HCWorkspaceEntry, HCCrossPassMixer, LoopCD-Hidden).
add_library(qwengine_kernels_loop STATIC
  loop_ops.cu
)
qwengine_cuda_target(qwengine_kernels_loop)
qwengine_internal_includes(qwengine_kernels_loop)
target_link_libraries(qwengine_kernels_loop PUBLIC qwengine_core)
