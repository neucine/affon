import { ComputeError, Provider } from tensor;
import tensor_metal.metal;
import .platform;
import { ProviderHooks } from .platform.provider;

fn available(device: string): bool {
    if device == "metal" {
        return metal.available_on_this_host();
    }
    return false;
}

fn provider_for_device(device: string, ordinal: u32
): Provider ! ComputeError {
    if device == "metal" {
        if ordinal != 0 {
            throw ComputeError.unavailable_device;
        }
        return metal.metal_provider();
    }
    throw ComputeError.unavailable_device;
}

fn report_error(device: string): void {
    const ignored = device;
}

pub fn install(): void {
    platform.configure(ProviderHooks {
        available: available,
        provider_for_device: provider_for_device,
        report_error: report_error
    });
}
