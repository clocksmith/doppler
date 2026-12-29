export interface HttpVerifiedShardWorkerRequest {
  readonly id: number;
  readonly url: string;
  readonly path?: string;
  readonly offset: number;
  readonly length: number;
  readonly expectedHash: string;
}

export interface HttpVerifiedShardWorkerSuccess {
  readonly id: number;
  readonly ok: true;
  readonly status: number;
  readonly rawByteLength: number;
  readonly byteLength: number;
  readonly buffer: ArrayBuffer;
}

export interface HttpVerifiedShardWorkerFailure {
  readonly id: number;
  readonly ok: false;
  readonly httpCompleted: boolean;
  readonly status: number;
  readonly rawByteLength: number;
  readonly error: {
    readonly name: string;
    readonly message: string;
  };
}

export interface HttpVerifiedShardWorkerFetchStart {
  readonly id: number;
  readonly event: 'fetch-start';
}

export type HttpVerifiedShardWorkerReply =
  | HttpVerifiedShardWorkerFetchStart
  | HttpVerifiedShardWorkerSuccess
  | HttpVerifiedShardWorkerFailure;
