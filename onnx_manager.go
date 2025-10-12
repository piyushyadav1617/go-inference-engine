package main

import (
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

// ONNXManager manages the ONNX Runtime environment and sessions
type ONNXManager struct {
	sync.Once
	mutex         sync.RWMutex
	isInitialized bool
	sessions      map[string]*Model //modelId to it's session mapping
}

func NewONNXManager() *ONNXManager {
	return &ONNXManager{isInitialized: false, sessions: make(map[string]*Model)}
}

// Initialize initializes the ONNX Runtime environment path: the path to the ONNX Runtime shared library
func (om *ONNXManager) Initialize(path string) error {
	om.mutex.Lock()
	defer om.mutex.Unlock()
	if om.isInitialized {
		return nil
	}
	// ort.SetSharedLibraryPath(path)
	err := ort.InitializeEnvironment()
	if err != nil {
		return err
	}
	om.isInitialized = true
	return nil
}

func (om *ONNXManager) DestroyEnvironment() {
	om.mutex.Lock()
	defer om.mutex.Unlock()

	for modelId, model := range om.sessions {
		if model != nil {
			model.Session.Destroy()
		}
		delete(om.sessions, modelId)
	}

	if om.isInitialized {
		ort.DestroyEnvironment()
		om.isInitialized = false
	}
}

func (om *ONNXManager) AddSession(modelId, modelPath string) error {
	om.mutex.Lock()
	defer om.mutex.Unlock()

	if _, ok := om.sessions[modelId]; ok {
		return nil
	}

	inputInfo, outPutInfo, err := ort.GetInputOutputInfo(modelPath)

	if err != nil {
		return fmt.Errorf("getInputOutputInfo: %w", err)
	}
	if len(inputInfo) < 1 {
		return fmt.Errorf("cannot retreive model input information")
	}
	if len(outPutInfo) < 1 {
		return fmt.Errorf("cannot retreive model output information")
	}
	inputSize := int64(inputInfo[0].Dimensions[1])
	outputSize := int64(outPutInfo[0].Dimensions[1])

	inputNames := make([]string, len(inputInfo))
	for i, inf := range inputInfo {
		inputNames[i] = inf.Name
	}
	outputNames := make([]string, len(outPutInfo))
	for i, inf := range outPutInfo {
		outputNames[i] = inf.Name
	}

	opts, err := ort.NewSessionOptions()
	if err != nil {
		return err
	}
	defer opts.Destroy()

	sess, err := ort.NewDynamicAdvancedSession(modelPath, inputNames, outputNames, opts)
	if err != nil {
		return err
	}

	om.sessions[modelId] = &Model{
		Session:     sess,
		InputNames:  inputNames,
		OutputNames: outputNames,
		InputSize:   inputSize,
		OutputSize:  outputSize,
	}
	return nil
}

func (om *ONNXManager) GetSession(modelId string) (*Model, error) {
	om.mutex.RLock()
	defer om.mutex.RUnlock()

	model, exists := om.sessions[modelId]
	if !exists {
		return nil, fmt.Errorf("session %s not found", modelId)
	}
	return model, nil
}

func (om *ONNXManager) DestroySession(modelId string) error {
	om.mutex.Lock()
	defer om.mutex.Unlock()

	model, exists := om.sessions[modelId]
	if !exists {
		return fmt.Errorf("session %s not found", modelId)
	}

	err := model.Session.Destroy()
	if err != nil {
		return err
	}

	delete(om.sessions, modelId)
	return nil
}

func (om *ONNXManager) Run(modelId string, input []float32) ([]float32, error) {
	model, exist := om.sessions[modelId]

	if !exist {
		return nil, fmt.Errorf("session %s not found", modelId)
	}
	inputShape := ort.NewShape(1, model.InputSize)
	inputTensor, err := ort.NewTensor(inputShape, input)
	if err != nil {
		return nil, err
	}
	defer inputTensor.Destroy()

	outputShape := ort.NewShape(1, model.OutputSize)

	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)

	if err != nil {
		return nil, err
	}
	defer outputTensor.Destroy()

	if err := model.Session.Run([]ort.Value{inputTensor}, []ort.Value{outputTensor}); err != nil {
		return nil, err
	}
	return outputTensor.GetData(), nil
}
