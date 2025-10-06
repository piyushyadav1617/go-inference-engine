package main

import "fmt"

func main() {
	// zipFile := "onnxmodel.zip"

	// // Generate a random 10-character directory name
	// randomDir := GnerateRandomString(10)
	// extractDir := randomDir

	// err := ExtractZip(zipFile, extractDir)
	// if err != nil {
	// 	fmt.Printf("Error extracting zip: %v\n", err)
	// 	return
	// }

	// fmt.Printf("Successfully extracted %s to %s\n", zipFile, extractDir)
	// LoadModel("bef9d57363/classification.onnx")
	om := NewONNXManager()
	err := om.Initialize("/usr/local/lib/libonnxruntime.so")
	if err != nil {
		fmt.Printf("Error initializing ONNX Runtime: %v\n", err)
		return
	}
	defer om.DestroyEnvironment()

	fmt.Println("ONNX Runtime initialized successfully")

}
