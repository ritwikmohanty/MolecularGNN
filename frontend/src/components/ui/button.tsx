import * as React from"react"
import { Slot } from"@radix-ui/react-slot"
import { clsx, type ClassValue } from"clsx"
import { twMerge } from"tailwind-merge"

export function cn(...inputs: ClassValue[]) {
 return twMerge(clsx(inputs))
}

export interface ButtonProps
 extends React.ButtonHTMLAttributes<HTMLButtonElement> {
 asChild?: boolean
 variant?:"default" |"outline" |"ghost" |"link" |"glow"
 size?:"default" |"sm" |"lg" |"icon"
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
 ({ className, variant ="default", size ="default", asChild = false, ...props }, ref) => {
 const Comp = asChild ? Slot :"button"
 
 const variants = {
 default:"bg-slate-50 text-slate-900 hover:bg-slate-200",
 outline:"border border-slate-800 bg-transparent hover:bg-slate-800 text-slate-100",
 ghost:"hover:bg-slate-800 hover:text-slate-50 text-slate-300",
 glow:"bg-white text-black hover:bg-slate-200 shadow-[0_0_20px_rgba(255,255,255,0.3)]",
 link:"text-slate-50 underline-offset-4 hover:underline",
 }
 
 const sizes = {
 default:"h-10 px-4 py-2",
 sm:"h-9 px-3",
 lg:"h-11 px-8",
 icon:"h-10 w-10",
 }

 return (
 <Comp
 className={cn("inline-flex items-center justify-center whitespace-nowrap text-sm font-medium ring-offset-background transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50",
 variants[variant],
 sizes[size],
 className
 )}
 ref={ref}
 {...props}
 />
 )
 }
)
Button.displayName ="Button"

export { Button }
