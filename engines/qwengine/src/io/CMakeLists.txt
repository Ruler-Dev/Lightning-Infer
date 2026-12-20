add_library(qwengine_io STATIC
  ple_store.cpp
)
qwengine_internal_includes(qwengine_io)
target_link_libraries(qwengine_io PUBLIC qwengine_core)
