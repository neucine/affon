import .cli;
import .platform.linux as platform;

fn main(): i32 {
    platform.install();
    return cli.run();
}
