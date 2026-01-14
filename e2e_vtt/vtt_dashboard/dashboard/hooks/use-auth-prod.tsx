"use client"

import { createContext, useContext, useState, useEffect, type ReactNode } from "react"


// const API = process.env.NEXT_PUBLIC_API_URL || "http://10.158.32.26:8008"
const API = process.env.NEXT_PUBLIC_API_URL || "https://dashboard-vctx.bankmega.local"

interface User {
  nip: string
  name: string
}

interface AuthContextType {
  user: User | null
  login: (credentials: { email: string; password: string }) => Promise<void>
  logout: () => Promise<void>
  isLoading: boolean
}

const AuthContext = createContext<AuthContextType | undefined>(undefined)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [isLoading, setIsLoading] = useState(true)

  useEffect(() => {
    // restore session
    const token = localStorage.getItem("access_token")
    if (!token) {
      setIsLoading(false)
      return
    }
    ;(async () => {
      try {
        const res = await fetch(`${API}/me`, {
          headers: { Authorization: `Bearer ${token}` },
        })
        if (!res.ok) throw new Error()
        const me: User = await res.json()
        setUser(me)
      } catch {
        localStorage.removeItem("access_token")
        setUser(null)
      } finally {
        setIsLoading(false)
      }
    })()
  }, [])

  const login = async (credentials: { email: string; password: string }) => {
    // NOTE: "email" field di form = NIP (biar kompatibel dengan komponen kamu)
    const res = await fetch(`${API}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nip: credentials.email, password: credentials.password }),
    })
    if (!res.ok) {
      const msg = await res.text().catch(() => "")
      throw new Error(msg || "Login gagal")
    }
    const data: { access_token: string } = await res.json()
    localStorage.setItem("access_token", data.access_token)

    // fetch profile
    const meRes = await fetch(`${API}/me`, {
      headers: { Authorization: `Bearer ${data.access_token}` },
    })
    if (!meRes.ok) throw new Error("Gagal mengambil profil")
    const me: User = await meRes.json()
    setUser(me)
  }

  const logout = async () => {
    const token = localStorage.getItem("access_token")
    try {
      if (token) {
        await fetch(`${API}/auth/logout`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
        })
      }
    } catch {
      // abaikan
    } finally {
      localStorage.removeItem("access_token")
      setUser(null)
    }
  }

  return (
    <AuthContext.Provider value={{ user, login, logout, isLoading }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (context === undefined) {
    throw new Error("useAuth must be used within an AuthProvider")
  }
  return context
}
