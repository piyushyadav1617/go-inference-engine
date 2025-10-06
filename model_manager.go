package main

import (
	ort "github.com/yalue/onnxruntime_go"
)

type Model struct {
	Session     *ort.DynamicAdvancedSession
	InputNames  []string
	OutputNames []string
	Features    []string
}

// func NewModel(inputNames []string, outputNames []string, features []string) *Model {
// 	return &Model{
// 		inputNames:  inputNames,
// 		outputNames: outputNames,
// 		features:    features,
// 	}
// }

func (m *Model) Destroy() {
	m.Session.Destroy()
}

func (m *Model) Predict(inputs []float32) (float32, error) {
	return 0, nil
}
