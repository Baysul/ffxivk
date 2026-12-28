// A C interface to dxbc-spirv, built as a shared library that dxbc_spirv.rs loads. Our changes to dxbc-spirv are in the
// patch next to this file:
//
//   patch -d <dxbc-spirv> -p1 < dxbc-spirv-dot-order.patch
//   g++ -std=c++17 -O3 -fPIC -shared -I <dxbc-spirv> dxbc_spirv.cpp <dxbc-spirv>/build/libdxbc_spv.a -o libffxivk_dxbc.so

#include "dxbc/dxbc_api.h"
#include "dxbc/dxbc_container.h"
#include "spirv/spirv_builder.h"
#include "spirv/spirv_mapping.h"

#include <cstdlib>

using namespace dxbc_spv;

namespace {

// Must match `binding` in lib.rs.
class Mapping : public spirv::ResourceMapping {
public:
  explicit Mapping(uint32_t set) : m_set(set) { }

  spirv::DescriptorBinding mapDescriptor(ir::ScalarType type, uint32_t, uint32_t index) override {
    uint32_t first = 0u;
    switch (type) {
      case ir::ScalarType::eCbv: first = 0u; break;
      case ir::ScalarType::eSrv: first = 32u; break;
      case ir::ScalarType::eUav: first = 192u; break;
      case ir::ScalarType::eSampler: first = 256u; break;
      default: first = 320u; break;
    }
    return { m_set, first + index };
  }

  uint32_t mapPushData(ir::ShaderStageMask) override { return 0u; }

private:
  uint32_t m_set;
};

}

// Returns the SPIR-V in a buffer for `ffxivk_dxbc_free`, or null when the shader could not be compiled.
extern "C" void* ffxivk_dxbc_compile(const void* dxbc, size_t size, uint32_t set, size_t* spirvSize) try {
  dxbc::Converter::Options convert = { };
  convert.includeDebugNames = false;
  convert.name = "shader";

  // As in dxbc-spirv's own command line tool.
  ir::CompileOptions compile = { };
  compile.bufferOptions.useTypedForSparseFeedback = true;
  compile.bufferIndexing.allowDynamicIndexing = true;
  compile.cseOptions.relocateDescriptorLoad = true;
  compile.cseOptions.resolveOverlappingLoads = true;
  compile.descriptorIndexing.optimizeDescriptorIndexing = true;
  // RADV's own conversions already do what D3D11 asks for: `ftoi` clamps and turns NaN into zero. None of
  // the 29,978 shaders in the files of the recorded frame uses `f32tof16`.
  compile.arithmeticOptions.lowerF32toF16 = false;
  compile.arithmeticOptions.lowerConvertFtoI = false;

  auto builder = dxbc::compileShaderToLegalizedIr(dxbc, size, convert, compile);
  if (!builder)
    return nullptr;

  spirv::SpirvBuilder::Options options = { };
  options.includeDebugNames = false;
  options.supportedRoundModesF16 = options.supportedRoundModesF32 = options.supportedRoundModesF64 =
    ir::RoundMode::eNearestEven | ir::RoundMode::eZero;
  options.supportedDenormModesF16 = options.supportedDenormModesF32 = options.supportedDenormModesF64 =
    ir::DenormMode::eFlush | ir::DenormMode::ePreserve;
  // D3D11 has rules for NaN and infinity (3.1 in its specification). Without this, the driver may act as if they never
  // happened, and orders calculations in another way. The device needs the feature `shaderFloatControls2`.
  options.floatControls2 = true;
  options.supportsZeroInfNanPreserveF16 = options.supportsZeroInfNanPreserveF32 =
    options.supportsZeroInfNanPreserveF64 = true;

  Mapping mapping(set);
  spirv::SpirvBuilder spirv(*builder, mapping, options);
  spirv.buildSpirvBinary();

  spirv.getSpirvBinary(*spirvSize, nullptr);
  void* result = std::malloc(*spirvSize);
  if (result)
    spirv.getSpirvBinary(*spirvSize, result);
  return result;
} catch (...) {
  return nullptr;
}

extern "C" void ffxivk_dxbc_free(void* spirv) {
  std::free(spirv);
}
