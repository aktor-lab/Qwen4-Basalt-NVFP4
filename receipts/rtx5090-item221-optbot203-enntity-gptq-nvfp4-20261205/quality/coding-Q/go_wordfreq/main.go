package main

import (
	"fmt"
	"sort"
	"strings"
)

type WordCount struct {
	Word  string
	Count int
}

func main() {
	text := "the cat and the hat and the bat"
	words := strings.Fields(text)

	freq := make(map[string]int)
	for _, w := range words {
		freq[w]++
	}

	counts := make([]WordCount, 0, len(freq))
	for word, count := range freq {
		counts = append(counts, WordCount{Word: word, Count: count})
	}

	sort.Slice(counts, func(i, j int) bool {
		if counts[i].Count != counts[j].Count {
			return counts[i].Count > counts[j].Count
		}
		return counts[i].Word < counts[j].Word
	})

	for _, wc := range counts {
		fmt.Printf("%s %d\n", wc.Word, wc.Count)
	}
}
