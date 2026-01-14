"use client"

import { createContext, useContext, useState, useEffect, type ReactNode } from "react"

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
    // Jika di development, cek apakah ada mock token → langsung set user
    if (process.env.NODE_ENV === "development") {
      const token = localStorage.getItem("access_token")
      if (token === "mock_token_for_dev") {
        setUser({ nip: "admin", name: "Admin Dev" })
        setIsLoading(false)
        return
      }
    }

    // Normal session restore (production atau dev tanpa mock)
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
    // 🚀 Bypass API di development
    if (process.env.NODE_ENV === "development") {
      if (credentials.email === "admin" && credentials.password === "admin") {
        const mockUser: User = { nip: "admin", name: "Admin Dev" }
        setUser(mockUser)
        localStorage.setItem("access_token", "mock_token_for_dev")
        return
      } else {
        throw new Error("NIP atau password salah (dev mode)")
      }
    }

    // 🔐 Normal API login (production)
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

    // Fetch user profile
    const meRes = await fetch(`${API}/me`, {
      headers: { Authorization: `Bearer ${data.access_token}` },
    })
    if (!meRes.ok) throw new Error("Gagal mengambil profil")
    const me: User = await meRes.json()
    setUser(me)
  }

  const logout = async () => {
    // Jika di dev dan pakai mock token, cukup bersihkan lokal
    if (
      process.env.NODE_ENV === "development" &&
      localStorage.getItem("access_token") === "mock_token_for_dev"
    ) {
      localStorage.removeItem("access_token")
      setUser(null)
      return
    }

    // Normal logout (production)
    const token = localStorage.getItem("access_token")
    try {
      if (token) {
        await fetch(`${API}/auth/logout`, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
        })
      }
    } catch {
      // abaikan error logout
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