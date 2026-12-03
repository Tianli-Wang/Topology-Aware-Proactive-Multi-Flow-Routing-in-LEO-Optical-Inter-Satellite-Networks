import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { twMerge } from "tailwind-merge";
import { clsx } from "clsx";

// shadcn/ui 的可组合按钮模式：asChild 保留链接等元素的原生语义。
const variants = cva(
  "inline-flex items-center justify-center rounded-md font-medium disabled:opacity-50 focus-visible:outline-2",
  {
    variants: {
      variant: { default: "primary", outline: "border border-slate-600" },
    },
    defaultVariants: { variant: "default" },
  },
);
export function Button({
  asChild = false,
  variant,
  className,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof variants> & { asChild?: boolean }) {
  const Component = asChild ? Slot : "button";
  return (
    <Component
      data-slot="button"
      className={twMerge(clsx(variants({ variant }), className))}
      {...props}
    />
  );
}
