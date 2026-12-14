// swift-tools-version: 6.0
// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
// The swift-tools-version declares the minimum version of Swift required to build this package.
//
// This manifest lives at the repository root so that the repository can be added
// as a Swift Package dependency by URL. The Swift sources live under `runtime/`.

import PackageDescription

let package = Package(
    name: "VectorSpace",
    platforms: [
        // Core ML `MLState` and `MLTensor` (used throughout) require iOS 18 / macOS 15.
        .macOS(.v15),
        .iOS(.v18),
    ],
    products: [
        .library(
            name: "VectorSpace",
            targets: ["VectorSpace"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.0.0"),
    ],
    targets: [
        .target(
            name: "VectorSpace",
            dependencies: [
                .product(name: "Transformers", package: "swift-transformers")
            ],
            path: "runtime/Sources/VectorSpace",
            resources: [],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "VectorSpaceTests",
            dependencies: [
                "VectorSpace",
                .product(name: "Transformers", package: "swift-transformers")
            ],
            path: "runtime/Tests/VectorSpaceTests",
            resources: [
                .copy("Fixtures")
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
    ]
)
