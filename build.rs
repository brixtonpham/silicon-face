fn main() {
    println!("cargo:rerun-if-changed=native/apple_bridge.h");
    println!("cargo:rerun-if-changed=native/apple_bridge.mm");
    println!("cargo:rerun-if-changed=native/live_portrait_bridge.h");
    println!("cargo:rerun-if-changed=native/live_portrait_bridge.mm");
    println!("cargo:rerun-if-changed=native/shaders.metal");

    cc::Build::new()
        .cpp(true)
        .file("native/apple_bridge.mm")
        .file("native/live_portrait_bridge.mm")
        .include("native")
        .flag("-x")
        .flag("objective-c++")
        .flag("-fobjc-arc")
        .flag("-std=c++17")
        .flag("-O3")
        .compile("apple_bridge");

    println!("cargo:rustc-link-lib=objc");
    for fw in [
        "Foundation",
        "Metal",
        "CoreML",
        "QuartzCore",
        "AppKit",
        "AVFoundation",
        "CoreMedia",
        "CoreMediaIO",
        "CoreVideo",
        "CoreGraphics",
        "Accelerate",
        "WebKit",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
