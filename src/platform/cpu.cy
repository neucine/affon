import { ComputeError, Provider } from tensor;
import { ProviderHooks } from .platform.provider;

fn cpu_available(device: string): bool {
    const ignored = device;
    return false;
}

fn cpu_provider_for_device(device: string, ordinal: u32
): Provider ! ComputeError {
    const ignored_device = device;
    const ignored_ordinal = ordinal;
    throw ComputeError.invalid_value;
}

fn cpu_report_error(device: string): void {
    const ignored = device;
}

pub fn hooks(): ProviderHooks {
    return ProviderHooks {
        available: cpu_available,
        provider_for_device: cpu_provider_for_device,
        report_error: cpu_report_error
    };
}
