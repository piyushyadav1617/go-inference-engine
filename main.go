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

	// fmt.Println("ONNX Runtime initialized successfully")

	// err = om.AddSession("90a4ef9dd7", "models/90a4ef9dd7/classification.onnx")
	// if err != nil {
	// 	fmt.Printf("Error adding session: %v\n", err)
	// 	return
	// }
	// fmt.Println("Session added successfully")

	// output, err := om.Run("90a4ef9dd7", []float32{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9})
	// if err != nil {
	// 	fmt.Printf("Error running session: %v\n", err)
	// 	return
	// }
	// fmt.Printf("Session run successfully, output: %v\n", output)
}
