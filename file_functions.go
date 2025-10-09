package main

import (
	"archive/zip"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

func ExtractZip(src, dest string) error {
	// Open the zip file for reading
	reader, err := zip.OpenReader(src)
	if err != nil {
		return fmt.Errorf("failed to open zip file: %w", err)
	}
	defer reader.Close()

	// Create destination directory if it doesn't exist
	err = os.MkdirAll(dest, 0755)
	if err != nil {
		return fmt.Errorf("failed to create destination directory: %w", err)
	}

	// Extract files
	for _, file := range reader.File {
		err := ExtractFile(file, dest)
		if err != nil {
			return fmt.Errorf("failed to extract file %s: %w", file.Name, err)
		}
	}

	return nil
}

func ExtractFile(file *zip.File, destDir string) error {
	// Clean the file path to prevent directory traversal attacks
	destPath := filepath.Join(destDir, file.Name)
	if !strings.HasPrefix(destPath, filepath.Clean(destDir)+string(os.PathSeparator)) {
		return fmt.Errorf("invalid file path: %s", file.Name)
	}

	// Create directory if the file is a directory
	if file.FileInfo().IsDir() {
		return os.MkdirAll(destPath, file.FileInfo().Mode())
	}

	// Create the directories for the file
	err := os.MkdirAll(filepath.Dir(destPath), 0755)
	if err != nil {
		return err
	}

	// Open the file in the zip
	rc, err := file.Open()
	if err != nil {
		return err
	}
	defer rc.Close()

	// Create the destination file
	outFile, err := os.OpenFile(destPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, file.FileInfo().Mode())
	if err != nil {
		return err
	}
	defer outFile.Close()

	// Copy the file contents
	_, err = io.Copy(outFile, rc)
	return err
}

// generateRandomString generates a cryptographically secure random string of the specified length
func GenerateRandomString(length int) string {
	// Calculate the number of bytes needed (hex encoding doubles the length)
	bytesNeeded := length / 2
	if length%2 != 0 {
		bytesNeeded++
	}

	// Generate random bytes
	randomBytes := make([]byte, bytesNeeded)
	_, err := rand.Read(randomBytes)
	if err != nil {
		// Fallback to a simple approach if crypto/rand fails
		return fmt.Sprintf("random_%d", length)
	}

	// Convert to hex string and truncate to desired length
	randomString := hex.EncodeToString(randomBytes)
	return randomString[:length]
}
