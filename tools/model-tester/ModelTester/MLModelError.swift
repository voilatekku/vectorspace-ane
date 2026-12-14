import Foundation

enum MLModelError: Error, LocalizedError {
    case modelNotFound
    
    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "Model file 'decoder0.mlmodelc' not found in app bundle"
        }
    }
}