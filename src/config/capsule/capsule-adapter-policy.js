import { canonicalizeLegacyEnumValue } from '../legacy-enum-values.js';
import policy from "../capsule-adapters.json" with { type: 'json' };
import kernels from "../kernels/registry.json" with { type: 'json' };

export const assertCapsuleAdapter = (ok, message) => { if (!ok) throw new Error(`Capsule adapter: ${message}`); };

export function validateCapsuleAdapterExecution(plan) {
  assertCapsuleAdapter(plan.schema === 'doppler.target-plan/v2', 'adapter execution requires TargetPlan v2');
  const declaration = plan.adapterExecution;
  assertCapsuleAdapter(declaration?.schema === 'doppler.capsule-adapter-execution/v1', 'selected TargetPlan must explicitly declare adapter execution');
  assertCapsuleAdapter(Number.isSafeInteger(declaration.maxAdapters) && declaration.maxAdapters > 0
    && declaration.maxAdapters <= policy.maximumAdapters && declaration.combination === policy.combination, 'unsupported composition');
  assertCapsuleAdapter(Array.isArray(declaration.formats) && declaration.formats.length > 0
    && declaration.formats.every(format => policy.formats.includes(canonicalizeLegacyEnumValue(format))), 'unsupported format');
  assertCapsuleAdapter(Array.isArray(declaration.operations) && declaration.operations.length > 0
    && declaration.operations.every(operation => plan.qualification.some(row =>
      (row.operation === undefined ? policy.legacyQualificationOperation : row.operation) === operation)), 'invalid adapter operations');
  assertCapsuleAdapter(Array.isArray(declaration.kernelModules) && declaration.kernelModules.length > 0
    && new Set(declaration.kernelModules).size === declaration.kernelModules.length, 'declared adapter kernel closure required');
  const closure = plan.initialExecutionIdentity?.kernelClosure;
  assertCapsuleAdapter(Array.isArray(closure), 'adapter execution requires an exact initial kernel closure');
  const selected = declaration.kernelModules.map(id => closure.find(row => row.moduleId === id));
  assertCapsuleAdapter(selected.every(Boolean), 'adapter kernel outside signed execution closure');
  assertCapsuleAdapter(Array.isArray(plan.kernelClosure) && selected.every(row => plan.kernelClosure.some(module =>
    module.moduleId === row.moduleId && module.digest === row.digest)), 'adapter kernel differs from packaged target closure');
  for (const operation of policy.requiredKernelOperations) {
    const variants = Object.values(kernels.operations[operation].variants);
    assertCapsuleAdapter(selected.some(row => variants.some(variant => variant.wgsl === row.file && variant.entryPoint === row.entry)),
      `missing declared ${operation} kernel for adapter execution`);
  }
  return declaration;
}
