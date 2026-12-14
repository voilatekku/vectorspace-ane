import SwiftUI

struct SingleModelView: View {
    @ObservedObject var viewModel: MLModelViewModel
    
    var body: some View {
        VStack(spacing: 20) {
            Text("Single Model Test")
                .font(.largeTitle)
                .fontWeight(.bold)
            
            if let error = viewModel.error {
                VStack {
                    Image(systemName: "exclamationmark.triangle")
                        .foregroundColor(.red)
                        .font(.largeTitle)
                    Text("Error: \(error)")
                        .foregroundColor(.red)
                        .multilineTextAlignment(.center)
                }
            } else {
                VStack(spacing: 16) {
                    if let modelDescription = viewModel.modelDescription {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 8) {
                                Text("Model Description:")
                                    .font(.headline)
                                Text(modelDescription)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            .padding()
                            .background(Color.gray.opacity(0.1))
                            .cornerRadius(8)
                        }
                        .frame(maxHeight: 200)
                    }
                    
                    Picker("Input Shape Option", selection: $viewModel.selectedOption) {
                        Text("0").tag(0)
                        Text("1").tag(1)
                        Text("2").tag(2)
                        Text("3").tag(3)
                    }
                    .pickerStyle(SegmentedPickerStyle())
                    
                    Button(action: {
                        Task {
                            await viewModel.loadSingleModel()
                        }
                    }) {
                        Text("Load Single Model")
                            .font(.headline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding()
                            .background(Color.blue)
                            .cornerRadius(10)
                    }
                    
                    
                    Button(action: {
                        Task {
                            await viewModel.runPrediction()
                        }
                    }) {
                        Text("Run Predictions (1 + 20)")
                            .font(.headline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding()
                            .background(Color.orange)
                            .cornerRadius(10)
                    }
                    
                    if viewModel.isRunning {
                        ProgressView("Running predictions...")
                            .progressViewStyle(CircularProgressViewStyle())
                    }
                    
                    if let lastResult = viewModel.lastPredictionResult {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Prediction Results:")
                                .font(.headline)
                            Text("First prediction: \(String(format: "%.2f", lastResult.firstPredictionTime))ms")
                                .foregroundColor(.blue)
                            Text("Average time (20 runs): \(String(format: "%.2f", lastResult.averagePredictionTime))ms")
                                .foregroundColor(.blue)
                        }
                        .padding()
                        .background(Color.green.opacity(0.1))
                        .cornerRadius(8)
                    }
                }
            }
            
            Spacer()
        }
        .padding()
    }
}
