package main

import (
	"fmt"
	"log"
	"os"

	ort "github.com/yalue/onnxruntime_go"
)

func LoadModel(modelPath string) {
	ort.SetSharedLibraryPath("/usr/local/lib/libonnxruntime.so")
	err := ort.InitializeEnvironment()
	if err != nil {
		log.Fatal("Failed to initialize ONNX Runtime:", err)
	}
	defer ort.DestroyEnvironment()

	inputData := []float32{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
	inputShape := ort.NewShape(1, 10)
	inputTensor, err := ort.NewTensor(inputShape, inputData)

	if err != nil {
		log.Fatal("Failed to create ONNX Runtime input tensor:", err)
	}
	defer inputTensor.Destroy()
	outputShape := ort.NewShape(1, 1)
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)

	if err != nil {
		log.Fatal("Failed to create ONNX Runtime output tensor:", err)
	}
	defer outputTensor.Destroy()

	session, err := ort.NewAdvancedSession(modelPath,
		[]string{"input"}, []string{"output"},
		[]ort.Value{inputTensor}, []ort.Value{outputTensor}, nil)

	if err != nil {
		log.Fatal("Failed to create ONNX Runtime session:", err)
	}
	defer session.Destroy()

	// Calling Run() will run the network, reading the current contents of the
	// input tensors and modifying the contents of the output tensors.
	err = session.Run()
	if err != nil {
		log.Fatal("Failed to run ONNX Runtime session:", err)
	}

	// Get a slice view of the output tensor's data.
	outputData := outputTensor.GetData()
	fmt.Println(outputData)
}

func ReadModelFile(filepath string) ([]byte, error) {
	data, err := os.ReadFile(filepath)
	if err != nil {
		return nil, fmt.Errorf("failed to read model file: %w", err)
	}
	return data, nil
}

func InitializeONNXEnvironment() error {
	ort.SetSharedLibraryPath("/usr/local/lib/libonnxruntime.so")
	err := ort.InitializeEnvironment()
	if err != nil {
		log.Fatal("Failed to initialize ONNX Runtime:", err)
	}
	return err
}
