// app/model_host/main.cpp - `saguaro-model`'s entry: the families this build carries, the part memory it binds.
#include "host_main.hpp"

#include "glimmer/glm_model.hpp"
#include "nemochonk/model/nc_model.hpp"

int main(int argc, char** argv) {
    nemochonk::model::register_nemochonk();
    saguaro::model::glimmer::register_glimmer();
#if defined(SAGUARO_HOST_DEVICE)
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory);
#else
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_host_part_memory);
#endif
}
