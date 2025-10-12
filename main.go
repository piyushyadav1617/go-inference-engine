package main

import (
	"fmt"

	"github.com/gin-gonic/gin"
)

func main() {

	// Initialize ONNX Runtime
	om := NewONNXManager()
	err := om.Initialize("/usr/local/lib/libonnxruntime.so")
	if err != nil {
		fmt.Printf("Error initializing ONNX Runtime: %v\n", err)
		return
	}
	defer om.DestroyEnvironment()

	//set up gin router
	router := gin.Default()
	router.GET("/health", healthCheck)
	router.POST("/upload", uploadModel)
	router.POST("/model/load/:id", loadModel)
	router.POST("/model/predict/:id", predict)
	router.Run(":8080")
}

func healthCheck(c *gin.Context) {
	c.JSON(200, gin.H{
		"status": "ok",
	})
}

func uploadModel(c *gin.Context) {
	//TODO:
	//get file from from data as a zip, extract it and save it to the models dire with the unique model id
	//and save the model info in the db
}

func loadModel(c *gin.Context) {
	//TODO:
	//load the model from the models dir using the model id and get the model info from the db
}

func predict(c *gin.Context) {
	//TODO:
	//get the model id from the url params
	//get the input data from the request body
	//run the model prediction
	//return the prediction result
}
