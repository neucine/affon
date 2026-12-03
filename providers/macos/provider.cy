import { ComputeError } from compute_core.lib;
import compute_core.lib as compute;
import compute_core_metal.metal;

pub fn provider_for_device(device: string, ordinal: u32
): compute.Provider ! ComputeError {
    if device == "metal" {
        if ordinal != 0 {
            throw ComputeError.unavailable_device;
        }
        return metal.metal_provider();
    }
    if device == "cuda" {
        return try compute.provider_for_target(compute.cuda_target(ordinal));
    }
    throw ComputeError.invalid_value;
}

pub fn available(device: string): bool {
    if device == "metal" {
        return metal.available_on_this_host();
    }
    return false;
}

pub fn report_error(device: string): void {
    const ignored = device;
}
