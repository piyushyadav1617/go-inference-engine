package main

import "fmt"

func main() {
	om := NewONNXManager()
	err := om.Initialize("/usr/local/lib/libonnxruntime.so")
	if err != nil {
		fmt.Printf("Error initializing ONNX Runtime: %v\n", err)
		return
	}
	defer om.DestroyEnvironment()

	fmt.Println("ONNX Runtime initialized successfully")

}
