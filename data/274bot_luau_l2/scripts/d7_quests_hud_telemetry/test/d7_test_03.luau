manifest {
    apiVersion = 2,
    name = "Artisan Skill Milestone Chart",
    version = "1.0.0",
    author = "artisan-hud",
    description = "Draws a gradient vertical bar chart of artisan skills against a target milestone.",
    category = "Telemetry",
    tags = { "artisan", "chart", "stats" },
    settings = {
        milestone = { type = "number", default = 70, min = 10, max = 99, label = "Milestone level" },
    },
    capabilities = {},
}

local ARTISAN = { "Cooking", "Crafting", "Smithing", "Fletching", "Herblore", "Firemaking" }
local bars: { { abbr: string, lvl: number } } = {}
local headerLine = ""
local metCount = 0

return {
    tick = function(api: Api)
        local goal = api.settings.num("milestone", 70)
        bars = {}
        metCount = 0
        for _, sk in ipairs(ARTISAN) do
            local s = api.stat(sk)
            local lvl = if s ~= nil then s.base else 0
            if lvl >= goal then metCount += 1 end
            table.insert(bars, { abbr = string.sub(sk, 1, 3), lvl = lvl })
        end
        local x, z, l = api.status.tile()
        local nm = api.status.name() or "artisan"
        local rn = if api.status.runEnabled() then "RUN" else "WALK"
        headerLine = string.format("%s (%d,%d,%d) %s", nm, x or 0, z or 0, l or 0, rn)

        if api.status.tick() >= 3 then
            api.stop("Artisan chart complete: " .. tostring(metCount) .. "/" .. tostring(#bars))
        end
    end,
    onPaint = function(ctx: PaintContext)
        local goal = api.settings.num("milestone", 70)
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(14, 14, 272, 148)

        ctx.font = "11px sans-serif"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(headerLine, 24, 30)

        -- Chart axes
        ctx.strokeStyle = "#64748b"
        ctx.lineWidth = 1
        ctx:beginPath()
        ctx:moveTo(32, 42)
        ctx:lineTo(32, 132)
        ctx:lineTo(274, 132)
        ctx:stroke()

        local grad = ctx:createLinearGradient(0, 42, 0, 132)
        grad:addColorStop(0, "#38bdf8")
        grad:addColorStop(1, "#1d4ed8")
        ctx.font = "10px monospace"
        for i, b in ipairs(bars) do
            local bx = 42 + (i - 1) * 38
            local h = math.floor(84 * math.min(1, b.lvl / math.max(1, goal)))
            ctx.fillStyle = if b.lvl >= goal then "#22c55e" else grad
            ctx:fillRect(bx, 132 - h, 24, h)
            local ok, m = pcall(function() return ctx:measureText(b.abbr) end)
            local tw = if ok and m ~= nil then m.width else #b.abbr * 6
            ctx.fillStyle = "#cbd5e1"
            ctx:fillText(b.abbr, bx + math.floor((24 - tw) / 2), 146)
            ctx.fillStyle = "#ffffff"
            ctx:fillText(tostring(b.lvl), bx + 4, 128 - h)
        end
    end,
    onStop = function(reason: string)
        api.log("Artisan Chart stopped:", reason, "met=" .. tostring(metCount))
    end,
}
