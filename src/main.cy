import .cli;
import .platform.macos as platform;

fn main(): i32 {
    platform.install();
    return cli.run();
}
