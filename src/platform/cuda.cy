import { ComputeError, Provider } from tensor;
import tensor_cuda.cuda;

pub fn available(device: string): bool {
    if device == "cuda" or device.starts_with("cuda:") {
        return cuda.available_on_this_host();
    }
    return false;
}

pub fn provider_for_device(device: string, ordinal: u32
): Provider ! ComputeError {
    if device == "cuda" or device.starts_with("cuda:") {
        if ordinal != 0 {
            throw ComputeError.unavailable_device;
        }
        return cuda.cuda_provider(ordinal);
    }
    throw ComputeError.unavailable_device;
}

pub fn report_error(device: string): void {
    if device == "cuda" or device.starts_with("cuda:") {
        cuda.report_error();
    }
}
