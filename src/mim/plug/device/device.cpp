#include "mim/plug/device/device.h"

#include <mim/phase.h>
#include <mim/plugin.h>

using namespace mim;

/// Registers normalizers as well as Phase%s and Pass%es for the Axm%s of this Plugin.
MIM_PLUGIN_ENTRY(device) { plugin.register_normalizers = plug::device::register_normalizers; }
