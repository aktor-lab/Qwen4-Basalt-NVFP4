package main

import (
	"errors"
	"fmt"
)

func fib(n int) (int, error) {
	if n < 0 {
		return 0, errors.New("negative input")
	}
	a, b := 0, 1
	for i := 0; i < n; i++ {
		a, b = b, a+b
	}
	return a, nil
}

func main() {
	result, err := fib(10)
	if err != nil {
		fmt.Println("error:", err)
	} else {
		fmt.Println(result)
	}

	result, err = fib(-1)
	if err != nil {
		fmt.Println("error:", err)
	} else {
		fmt.Println(result)
	}
}
