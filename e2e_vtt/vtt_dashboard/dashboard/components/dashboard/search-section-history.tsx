// app/dashboard/search-section-history.tsx
"use client"

import { useState, useEffect } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Search } from "lucide-react"

interface SearchSectionHistoryProps {
  onSearch: (query: string) => void
  onReset: () => void
  disabled: boolean
  initialQuery?: string
}

export function SearchSectionHistory({
  onSearch,
  onReset,
  disabled,
  initialQuery = ""
}: SearchSectionHistoryProps) {
  const [query, setQuery] = useState(initialQuery)

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    onSearch(query.trim())
  }

  useEffect(() => {
    setQuery(initialQuery)
  }, [initialQuery])

  return (
    <form onSubmit={handleSubmit} className="flex gap-2">
      <Input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Cari di history (tiket_id, agent_id, a_number, dll...)"
        className="flex-1 text-sm"
        disabled={disabled}
      />
      <Button type="submit" size="sm" disabled={disabled}>
        <Search className="h-4 w-4 mr-1" /> Cari
      </Button>
      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={onReset}
        disabled={!query || disabled}
      >
        Reset
      </Button>
    </form>
  )
}