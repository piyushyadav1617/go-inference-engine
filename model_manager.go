package main

import (
	ort "github.com/yalue/onnxruntime_go"
)

type Model struct {
	Session     *ort.DynamicAdvancedSession
	InputNames  []string
	OutputNames []string
	InputSize   int64
	OutputSize  int64
	Features    []string
}
