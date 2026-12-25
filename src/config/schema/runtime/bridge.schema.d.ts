/**
 * Bridge Config Schema
 *
 * Timeouts for the native messaging bridge between DOPPLER and the Chrome
 * extension. The native host decides which files it reads; nothing here limits it.
 *
 * @module config/schema/bridge
 */

/**
 * Per-operation timeouts for the native messaging bridge.
 */
export interface BridgeTimeoutConfigSchema {
  pingTimeoutMs: number;
  readTimeoutMs: number;
  listTimeoutMs: number;
  defaultTimeoutMs: number;
}

/** Default bridge timeout configuration */
export declare const DEFAULT_BRIDGE_TIMEOUT_CONFIG: BridgeTimeoutConfigSchema;

/**
 * Configuration for the native messaging bridge.
 */
export interface BridgeConfigSchema {
  /** Per-operation timeouts for bridge requests */
  timeouts: BridgeTimeoutConfigSchema;
}

/** Default bridge configuration */
export declare const DEFAULT_BRIDGE_CONFIG: BridgeConfigSchema;
