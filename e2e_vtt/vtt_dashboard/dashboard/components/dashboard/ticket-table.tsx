// app/dashboard/ticket-table.tsx
"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Button } from "@/components/ui/button"
import { Eye, Download } from "lucide-react"

export type BackendTicket = {
  julian_mis_date?: number | null
  id: string
  tiket_id?: string | null
  campaign?: string | null
  agent_id?: string | null
  status?: string | null
  created_by?: string | null
  created_time?: string | null
  a_number?: string | null
  context?: string | null
  processed_at?: number | null // timestamp (detik)
  __viewUrl?: string
  __downloadUrl?: string
}

export function TicketTable({
  rows,
  onViewPDF,
  onDownloadPDF,
  showProcessedAt = false,
  showActions = true, // 🔹 Tambahkan prop ini
}: {
  rows: BackendTicket[]
  onViewPDF: (t: BackendTicket) => void
  onDownloadPDF: (t: BackendTicket) => void
  showProcessedAt?: boolean
  showActions?: boolean // 🔹 default true agar backward-compatible
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Hasil Pencarian ({rows.length})</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="rounded-md border overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>julian_mis_date</TableHead>
                <TableHead>id</TableHead>
                <TableHead>tiket_id</TableHead>
                <TableHead>campaign</TableHead>
                <TableHead>agent_id</TableHead>
                <TableHead>status</TableHead>
                <TableHead>created_by</TableHead>
                <TableHead>created_time</TableHead>
                <TableHead>a_number</TableHead>
                <TableHead>context</TableHead>
                {showProcessedAt && <TableHead>processed_at</TableHead>}
                {showActions && <TableHead className="text-right">aksi</TableHead>}
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.length === 0 ? (
                <TableRow>
                  <TableCell
                    colSpan={
                      (showProcessedAt ? 1 : 0) +
                      (showActions ? 1 : 0) +
                      10 // jumlah kolom tetap tanpa processed_at & aksi
                    }
                    className="text-center text-muted-foreground"
                  >
                    Tidak ada data
                  </TableCell>
                </TableRow>
              ) : (
                rows.map((t, idx) => {
                  const key = `${t.id ?? "noid"}-${t.tiket_id ?? "notiket"}-${idx}`
                  const handleView = (e: React.MouseEvent) => {
                    e.preventDefault()
                    e.stopPropagation()
                    onViewPDF(t)
                  }
                  const handleDownload = (e: React.MouseEvent) => {
                    e.preventDefault()
                    e.stopPropagation()
                    onDownloadPDF(t)
                  }

                  return (
                    <TableRow key={key} className="hover:bg-muted/50">
                      <TableCell>{t.julian_mis_date ?? "-"}</TableCell>
                      <TableCell>{t.id}</TableCell>
                      <TableCell>{t.tiket_id ?? "-"}</TableCell>
                      <TableCell>{t.campaign ?? "-"}</TableCell>
                      <TableCell>{t.agent_id ?? "-"}</TableCell>
                      <TableCell>{t.status ?? "-"}</TableCell>
                      <TableCell>{t.created_by ?? "-"}</TableCell>
                      <TableCell>
                        {t.created_time
                          ? isNaN(Date.parse(String(t.created_time)))
                            ? String(t.created_time)
                            : new Date(String(t.created_time)).toLocaleString("id-ID")
                          : "-"}
                      </TableCell>
                      <TableCell>{t.a_number ?? "-"}</TableCell>
                      <TableCell className="max-w-[360px] truncate" title={t.context ?? ""}>
                        {t.context ?? "-"}
                      </TableCell>
                      {showProcessedAt && (
                        <TableCell>
                          {t.processed_at != null
                            ? new Date(t.processed_at * 1000).toLocaleString("id-ID")
                            : "-"}
                        </TableCell>
                      )}
                      {showActions && (
                        <TableCell className="text-right">
                          <div className="flex justify-end gap-2">
                            <Button variant="outline" size="sm" type="button" onClick={handleView}>
                              <Eye className="h-4 w-4 mr-1" /> Lihat PDF
                            </Button>
                            <Button variant="outline" size="sm" type="button" onClick={handleDownload}>
                              <Download className="h-4 w-4 mr-1" /> Unduh
                            </Button>
                          </div>
                        </TableCell>
                      )}
                    </TableRow>
                  )
                })
              )}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  )
}