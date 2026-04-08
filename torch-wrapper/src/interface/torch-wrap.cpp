#include <torch/script.h> // One-stop header.
#include <onnxruntime_cxx_api.h>
#include <unordered_map>

#include <iostream>
#include <memory>
#include <cassert>
#include <string>

static thread_local std::unordered_map<int, torch::jit::script::Module> pytorch_models;
static thread_local std::unordered_map<int, std::unique_ptr<Ort::Session>> onnx_sessions;
static thread_local std::unordered_map<int, bool> is_onnx_map; 
static thread_local std::unordered_map<int, bool> is_model_loaded;

// Single global ONNX Runtime environment, shared across all sessions.
static thread_local Ort::Env ort_env{ORT_LOGGING_LEVEL_WARNING, "TorchClim"};

enum InitState {
	MODEL_LOADING_FAILED = -1,
	MODEL_LOADED_SUCCESSFULLY = 1,
	MODEL_ALREADY_LOADED = 2
};



extern "C"
int torch_wrap_create(int model_id, const char* script_path) {
    // Check if THIS specific model ID is already loaded
    if( is_model_loaded[model_id] ) {
        return MODEL_ALREADY_LOADED;
    }

    assert( script_path != NULL );
    std::string path_str(script_path);

    try {
        if (path_str.find(".onnx") != std::string::npos) {
            is_onnx_map[model_id] = true;
            Ort::SessionOptions session_options;
            session_options.SetIntraOpNumThreads(1);
            session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
            
            onnx_sessions[model_id] = std::make_unique<Ort::Session>(ort_env, path_str.c_str(), session_options);
        } else {
            is_onnx_map[model_id] = false;
            pytorch_models[model_id] = torch::jit::load( script_path );
            pytorch_models[model_id].to(torch::kCPU);
        }
        
        is_model_loaded[model_id] = true;
    }
    catch (const std::exception& e) {
        std::cerr << "error loading model ID " << model_id << "\n" << e.what();
        return MODEL_LOADING_FAILED;
    }

    return MODEL_LOADED_SUCCESSFULLY;
}

extern "C"
void torch_wrap_predict(int model_id, float i_buffer[], int i_size, float o_buffer[], int* o_size, int* retval, int loopback) {
	static thread_local torch::jit::script::Module module;
	static thread_local bool is_loaded = false;
	bool do_log = false;
	int status = 0;

	//const char * script_path = "/g/data/w42/daf561/repo/spcam-ml/libtorch-plugin/torch-wrapper/data/static/static_model.pt";
	//-const char * script_path = "/g/data/w42/daf561/repo/spcam-ml/libtorch-plugin/torch-wrapper/data/seed_609_grad_reg/export_model_01-04-23.pt";
	//-const char * script_path = "/g/data/w42/daf561/repo/spcam-ml/libtorch-plugin/torch-wrapper/data/seed_345_grad_reg_eq_constraints/export_model_01-20-23.pt";
	//const char * script_path = "/g/data/w42/daf561/repo/spcam-ml/libtorch-plugin/torch-wrapper/data/seed_345_grad_reg_eq_constraints_v2/export_model_03-21-23.pt";

	std::string script_path_str;
    if (model_id == 1) {
        script_path_str = "/scratch/up6/rl5378/torchclim/dummy_model.onnx";
    } else if (model_id == 2) {
        script_path_str = "/scratch/up6/rl5378/torchclim/dummy.pt";
    } else {
        std::cerr << "Error: Unknown model_id " << model_id << "\n";
        (*retval) = -1;
        return;
    }
    const char * script_path = script_path_str.c_str();

	//

	//test mode
	if( loopback ) {
		for( int i=0; i < (*o_size); i++) {
			o_buffer[i] = (float)(i+1);
		}

		*retval = 3;
		return;
	}


	if( !is_model_loaded[model_id] ) {
		status = torch_wrap_create( model_id, script_path );
		if( status != MODEL_LOADED_SUCCESSFULLY ) {
        		(*retval) = -1;
			return;
		}
		is_loaded = true;
		//try {
		//	// Deserialize the ScriptModule from a file using torch::jit::load().
		//	module = torch::jit::load( script_path );
		//	module.to(torch::kCPU);
		//	is_loaded = true;
		//}
		//catch (const c10::Error& e) {
		//std::cerr << "error loading the model 111\n" << e.msg();
        	//	(*retval) = -1;
		//return;
  		//}
	}

	if (is_onnx_map[model_id]) {
		Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
		std::vector<int64_t> input_shape = {1, i_size};
		Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
			memory_info, i_buffer, i_size, input_shape.data(), input_shape.size());
		
		const char* input_names[] = {"input"};
		const char* output_names[] = {"output"};

		auto output_tensors = onnx_sessions[model_id]->Run(
            Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

		float* floatarr = output_tensors.front().GetTensorMutableData<float>();

		auto type_info = output_tensors.front().GetTensorTypeAndShapeInfo();
		if(*o_size != type_info.GetElementCount()) {
			throw std::invalid_argument("ONNX output size mismatch");
		}

		std::memcpy(o_buffer, floatarr, (*o_size)*sizeof(float));
		(*retval) = 1;

	} else {

		auto options = torch::TensorOptions().dtype(at::kFloat).device(torch::kCPU);
		torch::Tensor i_tens = torch::from_blob(i_buffer, {1, i_size}, options).to(torch::kFloat32);

		std::vector<torch::jit::IValue> inputs;
		/*inputs.push_back(torch::ones({20, 164}));*/
		inputs.push_back( i_tens );

		// Execute the model and turn its output into a tensor.
		at::Tensor output = pytorch_models[model_id].forward(inputs).toTensor();

		if(!output.is_contiguous()) {
			//moving to contigeous memory before copy
			output = output.contiguous();
		}

		//check if Tensor::numel() is a better option - especially if moving to vectors
		if(*o_size != output.sizes()[1]) {
			std::ostringstream msg;
			msg << "torch-wrap output buffer size (" << *o_size << 
				") does not match the model output size (" << output.sizes()[1] << ").";

			output.dtype();
			throw std::invalid_argument(msg.str());
		}

		std::memcpy(o_buffer, output.data_ptr<float>(), (*o_size)*sizeof(float));

		(*retval) = 1;

	}

	//look for extreme radiation and precip values
	//for (int i=52; i<68; i++) { 
	//	if(output[0][i].item<float>() > 1500.0) {
	//		do_log = true;
	//		break;
	//	}
	//}

	if(do_log) {
		//*
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		std::cout << "torch-wrap log start:\n";
		//printf ("psl, srfrad: %6.10f, %6.10f \n", o_buffer[219], o_buffer[214]);
		//std::cout << "torch-wrap output.is_contiguous : " << output.is_contiguous() << "\n";
		//std::cout << "torch-wrap output.is_contiguous : " << output.is_contiguous() << "\n";
		//std::cout << "torch-wrap output.strides : " << output.strides() << "\n";
		//std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		//std::cout << "torch-wrap inputs : " << i_tens << "\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		//std::cout << "torch-wrap outputs: " << output << "\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		//std::cout << "torch-wrap i_tens num elements: " << i_tens.numel() << "\n";
		//std::cout << "torch-wrap outputs num elements: " << output.numel() << "\n";
		//std::cout << "torch-wrap i_tens elements dtype: " << torch::typeMetaToScalarType(i_tens.dtype()) << "\n";
		//std::cout << "torch-wrap outputs elements dtype: " << torch::typeMetaToScalarType(output.dtype()) << "\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		std::cout << "torch-wrap log end:\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++\n";
		//*/
	}
}


