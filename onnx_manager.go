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
	return &ONNXManager{}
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
	if _, ok := om.sessions[modelId]; ok {
		return nil
	}
	options, err := ort.NewSessionOptions()
	if err != nil {
		return err
	}
	defer options.Destroy()

	session, err := ort.NewDynamicAdvancedSession(modelPath, []string{}, []string{}, options)
	if err != nil {
		return err
	}
	om.sessions[modelId] = session
	return nil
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

func (om *ONNXManager) Run(modelId string, inputs []ort.Value) {

}
