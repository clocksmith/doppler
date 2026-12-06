import type { Tensor } from '../../gpu/tensor.js';

type PooledTensor = Pick<Tensor, 'buffer'> | null | undefined;
type ProjectionGradients = { A?: PooledTensor; B?: PooledTensor } | null | undefined;

export declare function releaseTensor(tensor: PooledTensor): void;
export declare function releaseTensorMap(tensors: Record<string, PooledTensor> | null | undefined): void;
export declare function releaseProjectionGradients(gradients: ProjectionGradients): void;
export declare function releaseLoraGradients(projections: Record<string, ProjectionGradients> | null | undefined): void;

export declare function disposePrefillSnapshot(result?: { cache?: { destroy?(): void; clear?(): void } | null } | null): void;
