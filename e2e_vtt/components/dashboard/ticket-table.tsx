"use client"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Eye, Download, Calendar, User, AlertCircle } from "lucide-react"
import type { TicketData } from "./dashboard"

interface TicketTableProps {
  tickets: TicketData[]
  onViewPDF: (ticket: TicketData) => void
  onDownloadPDF: (ticket: TicketData) => void
}

export function TicketTable({ tickets, onViewPDF, onDownloadPDF }: TicketTableProps) {
  const getStatusBadge = (status: TicketData["status"]) => {
    const variants = {
      open: "bg-red-500/10 text-red-500 border-red-500/20",
      "in-progress": "bg-yellow-500/10 text-yellow-500 border-yellow-500/20",
      closed: "bg-green-500/10 text-green-500 border-green-500/20",
    }

    const labels = {
      open: "Terbuka",
      "in-progress": "Dalam Proses",
      closed: "Selesai",
    }

    return (
      <Badge variant="outline" className={variants[status]}>
        {labels[status]}
      </Badge>
    )
  }

  const getPriorityBadge = (priority: TicketData["priority"]) => {
    const variants = {
      low: "bg-blue-500/10 text-blue-500 border-blue-500/20",
      medium: "bg-orange-500/10 text-orange-500 border-orange-500/20",
      high: "bg-red-500/10 text-red-500 border-red-500/20",
    }

    const labels = {
      low: "Rendah",
      medium: "Sedang",
      high: "Tinggi",
    }

    return (
      <Badge variant="outline" className={variants[priority]}>
        {labels[priority]}
      </Badge>
    )
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <AlertCircle className="h-5 w-5 text-primary" />
          Hasil Pencarian
        </CardTitle>
        <CardDescription>Ditemukan {tickets.length} tiket yang sesuai dengan pencarian</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="rounded-md border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>No. Tiket</TableHead>
                <TableHead>Judul</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Prioritas</TableHead>
                <TableHead>Tanggal</TableHead>
                <TableHead>Assignee</TableHead>
                <TableHead className="text-right">Aksi</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {tickets.map((ticket) => (
                <TableRow key={ticket.id} className="hover:bg-muted/50">
                  <TableCell className="font-mono font-medium">{ticket.ticketNumber}</TableCell>
                  <TableCell>
                    <div>
                      <p className="font-medium text-foreground">{ticket.title}</p>
                      <p className="text-sm text-muted-foreground line-clamp-1">{ticket.description}</p>
                    </div>
                  </TableCell>
                  <TableCell>{getStatusBadge(ticket.status)}</TableCell>
                  <TableCell>{getPriorityBadge(ticket.priority)}</TableCell>
                  <TableCell>
                    <div className="flex items-center gap-2 text-sm text-muted-foreground">
                      <Calendar className="h-4 w-4" />
                      {new Date(ticket.createdAt).toLocaleDateString("id-ID")}
                    </div>
                  </TableCell>
                  <TableCell>
                    <div className="flex items-center gap-2 text-sm">
                      <User className="h-4 w-4 text-muted-foreground" />
                      {ticket.assignee}
                    </div>
                  </TableCell>
                  <TableCell className="text-right">
                    <div className="flex items-center justify-end gap-2">
                      <Button variant="outline" size="sm" onClick={() => onViewPDF(ticket)} className="h-8">
                        <Eye className="h-4 w-4 mr-1" />
                        Lihat PDF
                      </Button>
                      <Button variant="outline" size="sm" onClick={() => onDownloadPDF(ticket)} className="h-8">
                        <Download className="h-4 w-4 mr-1" />
                        Unduh
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>

        {/* Summary Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-6">
          <Card className="bg-muted/30">
            <CardContent className="p-4">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm text-muted-foreground">Total Tiket</p>
                  <p className="text-2xl font-bold text-foreground">{tickets.length}</p>
                </div>
                <AlertCircle className="h-8 w-8 text-primary" />
              </div>
            </CardContent>
          </Card>

          <Card className="bg-muted/30">
            <CardContent className="p-4">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm text-muted-foreground">Prioritas Tinggi</p>
                  <p className="text-2xl font-bold text-red-500">
                    {tickets.filter((t) => t.priority === "high").length}
                  </p>
                </div>
                <AlertCircle className="h-8 w-8 text-red-500" />
              </div>
            </CardContent>
          </Card>

          <Card className="bg-muted/30">
            <CardContent className="p-4">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm text-muted-foreground">Dalam Proses</p>
                  <p className="text-2xl font-bold text-yellow-500">
                    {tickets.filter((t) => t.status === "in-progress").length}
                  </p>
                </div>
                <AlertCircle className="h-8 w-8 text-yellow-500" />
              </div>
            </CardContent>
          </Card>
        </div>
      </CardContent>
    </Card>
  )
}
