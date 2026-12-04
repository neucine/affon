import { ComputeError, Provider } from tensor;

pub struct ProviderHooks {
    pub available: fn (device: string): bool;
    pub provider_for_device: fn (device: string, ordinal: u32): Provider ! ComputeError;
    pub report_error: fn (device: string): void;
}
