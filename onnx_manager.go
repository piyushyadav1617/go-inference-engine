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
	sessions      map[string]*ort.DynamicAdvancedSession //modelId to it's session mapping
}

func NewONNXManager() *ONNXManager {
	return &ONNXManager{isInitialized: false, sessions: make(map[string]*ort.DynamicAdvancedSession)}
}

// Initialize initializes the ONNX Runtime environment path: the path to the ONNX Runtime shared library
func (om *ONNXManager) Initialize(path string) error {
	om.mutex.Lock()
	defer om.mutex.Unlock()
	if om.isInitialized {
		return nil
	}
	ort.SetSharedLibraryPath(path)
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

	for modelId, session := range om.sessions {
		if session != nil {
			session.Destroy()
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

	inInfos, outInfos, err := ort.GetInputOutputInfo(modelPath)

	if err != nil {
		return fmt.Errorf("GetInputOutputInfo: %w", err)
	}

	inNames := make([]string, len(inInfos))
	for i, inf := range inInfos {
		inNames[i] = inf.Name
	}
	outNames := make([]string, len(outInfos))
	for i, inf := range outInfos {
		outNames[i] = inf.Name
	}

	opts, err := ort.NewSessionOptions()
	if err != nil {
		return err
	}
	defer opts.Destroy()

	sess, err := ort.NewDynamicAdvancedSession(modelPath, inNames, outNames, opts)
	if err != nil {
		return err
	}
	fmt.Println(sess)

	om.sessions[modelId] = sess
	return nil
}

func (om *ONNXManager) GetSession(modelId string) (*ort.DynamicAdvancedSession, error) {
	om.mutex.RLock()
	defer om.mutex.RUnlock()

	session, exists := om.sessions[modelId]
	if !exists {
		return nil, fmt.Errorf("session %s not found", modelId)
	}
	return session, nil
}

func (om *ONNXManager) DestroySession(modelId string) error {
	om.mutex.Lock()
	defer om.mutex.Unlock()

	session, exists := om.sessions[modelId]
	if !exists {
		return fmt.Errorf("session %s not found", modelId)
	}

	err := session.Destroy()
	if err != nil {
		return err
	}

	delete(om.sessions, modelId)
	return nil
}

func (om *ONNXManager) Run(modelId string, input []float32) ([]float32, error) {
	sess, exist := om.sessions[modelId]

	if !exist {
		return nil, fmt.Errorf("session %s not found", modelId)
	}

	inputShape := ort.NewShape(1, 10)
	inputTensor, err := ort.NewTensor(inputShape, input)
	if err != nil {
		return nil, err
	}
	defer inputTensor.Destroy()

	outputShape := ort.NewShape(1, 1)
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		return nil, err
	}

	if err := sess.Run([]ort.Value{inputTensor}, []ort.Value{outputTensor}); err != nil {
		return nil, err
	}
	return outputTensor.GetData(), nil
}
