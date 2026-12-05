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
	if v, err := fib(10); err != nil {
		fmt.Println("error:", err)
	} else {
		fmt.Println(v)
	}
	if v, err := fib(-1); err != nil {
		fmt.Println("error:", err)
	} else {
		fmt.Println(v)
	}
}
