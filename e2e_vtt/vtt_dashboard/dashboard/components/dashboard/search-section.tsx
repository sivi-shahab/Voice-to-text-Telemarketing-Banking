"use client"

import type React from "react"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Search, Loader2 } from "lucide-react"

interface SearchSectionProps {
  onSearch: (ticketId: string) => void
  isSearching: boolean
}

export function SearchSection({ onSearch, isSearching }: SearchSectionProps) {
  const [ticketId, setTicketId] = useState("")

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (ticketId.trim()) {
      onSearch(ticketId.trim())
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Search className="h-5 w-5 text-primary" />
          Pencarian Tiket
        </CardTitle>
        <CardDescription>Masukkan nomor tiket untuk mencari data dan dokumen terkait</CardDescription>
      </CardHeader>
      <CardContent>
        <form onSubmit={handleSubmit} className="flex gap-4">
          <div className="flex-1">
            <Input
              placeholder="Masukkan nomor tiket (contoh: TKT-001)"
              value={ticketId}
              onChange={(e) => setTicketId(e.target.value)}
              disabled={isSearching}
              className="h-11"
            />
          </div>
          <Button type="submit" disabled={isSearching || !ticketId.trim()} className="h-11 px-6">
            {isSearching ? (
              <>
                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                Mencari...
              </>
            ) : (
              <>
                <Search className="h-4 w-4 mr-2" />
                Cari
              </>
            )}
          </Button>
        </form>
      </CardContent>
    </Card>
  )
}
