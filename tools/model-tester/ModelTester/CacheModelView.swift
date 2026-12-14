import SwiftUI
import CoreML

struct CacheModelView: View {
    @ObservedObject var viewModel: MLModelViewModel
    @State private var cacheModel: MLModel?
    @State private var isLoadingCache = false
    @State private var isRunningPrediction = false
    @State private var cacheError: String?
    @State private var predictionResult: String?
    
    var body: some View {
        VStack(spacing: 20) {
            Text("Cache Model Testing")
                .font(.title2)
                .fontWeight(.semibold)
            
            VStack(spacing: 15) {
                Button(action: loadCacheModel) {
                    HStack {
                        if isLoadingCache {
                            ProgressView()
                                .scaleEffect(0.8)
                        }
                        Text(isLoadingCache ? "Loading..." : "Load cache.mlmodelc")
                    }
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(8)
                }
                .disabled(isLoadingCache)
                
                Button(action: runCachePrediction) {
                    HStack {
                        if isRunningPrediction {
                            ProgressView()
                                .scaleEffect(0.8)
                        }
                        Text(isRunningPrediction ? "Running..." : "Run Prediction")
                    }
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(cacheModel != nil ? Color.green : Color.gray)
                    .foregroundColor(.white)
                    .cornerRadius(8)
                }
                .disabled(cacheModel == nil || isRunningPrediction)
            }
            
            if let error = cacheError {
                Text("Error: \(error)")
                    .foregroundColor(.red)
                    .padding()
                    .background(Color.red.opacity(0.1))
                    .cornerRadius(8)
            }
            
            if let result = predictionResult {
                Text("Result: \(result)")
                    .padding()
                    .background(Color.green.opacity(0.1))
                    .cornerRadius(8)
            }
            
            if let model = cacheModel {
                ScrollView {
                    Text("Model Description:")
                        .font(.headline)
                    Text(model.modelDescription.description)
                        .font(.system(.caption, design: .monospaced))
                        .padding()
                        .background(Color.gray.opacity(0.1))
                        .cornerRadius(8)
                }
            }
            
            Spacer()
        }
        .padding()
    }
    
    private func loadCacheModel() {
        Task {
            await MainActor.run {
                isLoadingCache = true
                cacheError = nil
                cacheModel = nil
            }
            
            do {
                guard let modelURL = Bundle.main.url(forResource: "cache", withExtension: "mlmodelc") else {
                    await MainActor.run {
                        cacheError = "cache.mlmodelc not found in bundle"
                        isLoadingCache = false
                    }
                    return
                }
                
                let config = MLModelConfiguration()
                config.computeUnits = .cpuAndNeuralEngine
                let model = try MLModel(contentsOf: modelURL, configuration: config)
                
                await MainActor.run {
                    cacheModel = model
                    isLoadingCache = false
                }
            } catch {
                await MainActor.run {
                    cacheError = "Failed to load model: \(error.localizedDescription)"
                    isLoadingCache = false
                }
            }
        }
    }
    
    private func runCachePrediction() {
        guard let model = cacheModel else { return }
        
        Task {
            await MainActor.run {
                isRunningPrediction = true
                cacheError = nil
                predictionResult = nil
            }
            
            do {
                let x = MLTensor(repeating: 2, shape: [1, 1, 1024], scalarType: Float16.self)
                let pos = MLTensor(repeating: 100, shape: [1], scalarType: Int32.self)
                let mask = MLTensor(randomUniform: [1, 1, 128], scalarType: Float16.self)
                
                let inputs: [String: MLTensor] = [
                    "x": x,
                    "cos": mask,
                    "sin": mask,
                    "mask": mask,
                    "seqStart": pos
                ]
                
                let state = model.makeState()
                let result = try await model.prediction(from: inputs, using: state)
                state.withMultiArray(for: "kvCache") { stateMultiArray in
                    print("kvCache shape: \(stateMultiArray.shape)")
                    print("kvCache [0, 11, 100, 0:5]:")
                    for i in 0..<5 {
                        let index = [0, 11, 100, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }
                    print("kvCache [0, 0, 99, 0:5]:")
                    for i in 0..<5 {
                        let index = [0, 0, 99, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }
                    print("kvCache [0, 11, 99, 0:5]:")
                    for i in 0..<5 {
                        let index = [0, 11, 99, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }

                    print("kvCache [1, 11, 100, 0:5]:")
                    for i in 0..<5 {
                        let index = [1, 11, 100, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }
                    print("kvCache [1, 0, 99, 0:5]:")
                    for i in 0..<5 {
                        let index = [1, 0, 99, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }
                    print("kvCache [1, 11, 99, 0:5]:")
                    for i in 0..<5 {
                        let index = [1, 11, 99, i].map { NSNumber(value: $0) }
                        let value = stateMultiArray[index]
                        print("  [\(i)]: \(value)")
                    }
                }
                
                let outputKeys = result.keys.joined(separator: ", ")
                await MainActor.run {
                    isRunningPrediction = false
                }
            } catch {
                await MainActor.run {
                    cacheError = "Prediction failed: \(error.localizedDescription)"
                    isRunningPrediction = false
                }
            }
        }
    }
}
