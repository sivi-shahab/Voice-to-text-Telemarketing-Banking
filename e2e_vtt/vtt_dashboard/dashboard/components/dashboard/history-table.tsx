// app/dashboard/history-table.tsx
"use client"

import { Button } from "@/components/ui/button"
import { TicketTable } from "./ticket-table"
import { RotateCcw, ChevronLeft, ChevronRight } from "lucide-react"
import type { BackendTicket } from "./ticket-table"

interface HistoryTableProps {
  rows: BackendTicket[]
  isLoading: boolean
  error: string | null
  currentPage: number
  totalPages: number
  onRefresh: () => void
  onPageChange: (page: number) => void
  searchQuery: string
}

export function HistoryTable({
  rows,
  isLoading,
  error,
  currentPage,
  totalPages,
  onRefresh,
  onPageChange,
  searchQuery
}: HistoryTableProps) {
  return (
    <div className="space-y-4">
      <div className="flex justify-between items-center">
        <h2 className="text-lg font-semibold">
          Data Historis ({searchQuery ? `Hasil: "${searchQuery}"` : "Semua Data"})
        </h2>
        <Button
          variant="outline"
          size="sm"
          onClick={onRefresh}
          disabled={isLoading}
        >
          <RotateCcw className="h-4 w-4 mr-2" />
          {isLoading ? "Memperbarui..." : "Refresh"}
        </Button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-800">
          {error}
        </div>
      )}

      {isLoading && currentPage === 1 ? (
        <div className="text-center py-8 text-muted-foreground">Memuat data...</div>
      ) : (
        <>
          <TicketTable 
            rows={rows}
            onViewPDF={() => {}}
            onDownloadPDF={() => {}}
            showProcessedAt={true}
            showActions={false}
          />

          {totalPages > 1 && (
            <div className="flex justify-between items-center pt-4">
              <Button
                variant="outline"
                size="sm"
                onClick={() => onPageChange(Math.max(1, currentPage - 1))}
                disabled={currentPage <= 1 || isLoading}
              >
                <ChevronLeft className="h-4 w-4 mr-1" /> Sebelumnya
              </Button>

              <span className="text-sm text-muted-foreground">
                Halaman {currentPage} dari {totalPages}
              </span>

              <Button
                variant="outline"
                size="sm"
                onClick={() => onPageChange(currentPage + 1)}
                disabled={currentPage >= totalPages || isLoading}
              >
                Selanjutnya <ChevronRight className="h-4 w-4 ml-1" />
              </Button>
            </div>
          )}
        </>
      )}
    </div>
  )
}