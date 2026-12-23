manifest {
    apiVersion = 2,
    name = "Boost and Drain Stat Diff Overlay",
    version = "1.0.0",
    author = "stat-watch",
    description = "Highlights boosted or drained stats in a clipped rounded overlay.",
    category = "Telemetry",
    tags = { "stats", "boosts", "combat" },
    settings = {
        maxTicks = { type = "number", default = 3, min = 1, max = 12, label = "Max ticks" },
    },
    capabilities = {},
}

local AUDIT_SKILLS = {
    "Attack", "Strength", "Defence", "Hitpoints", "Ranged",
    "Prayer", "Magic", "Agility", "Herblore",
}
local diffs: { { name: string, delta: number, cur: number, base: number } } = {}
local inCombat = false
local tickNow = 0
local boostedCount = 0
local drainedCount = 0

return {
    tick = function(api: Api)
        tickNow = api.status.tick()
        inCombat = api.status.inCombat()
        diffs = {}
        boostedCount, drainedCount = 0, 0
        for _, sk in ipairs(AUDIT_SKILLS) do
            local s = api.stat(sk)
            if s ~= nil then
                local d = s.level - s.base
                if d > 0 then boostedCount += 1 elseif d < 0 then drainedCount += 1 end
                table.insert(diffs, { name = sk, delta = d, cur = s.level, base = s.base })
            end
        end
        if tickNow >= api.settings.num("maxTicks", 3) then
            api.stop("Stat diff audit done")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(22, 14)
        ctx:lineTo(220, 14)
        ctx:quadraticCurveTo(230, 14, 230, 24)
        ctx:lineTo(230, 178)
        ctx:quadraticCurveTo(230, 188, 220, 188)
        ctx:lineTo(22, 188)
        ctx:quadraticCurveTo(12, 188, 12, 178)
        ctx:lineTo(12, 24)
        ctx:quadraticCurveTo(12, 14, 22, 14)
        ctx:closePath()
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)"
        ctx:fill()
        ctx:clip()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = if inCombat then "#f87171" else "#38bdf8"
        ctx:fillText(string.format("Stat Diffs (t=%d %s)", tickNow, if inCombat then "CBT" else "IDLE"), 20, 32)
        ctx.font = "11px monospace"
        for i, row in ipairs(diffs) do
            local sign = if row.delta > 0 then "+" else ""
            ctx.fillStyle = if row.delta > 0 then "#4ade80" elseif row.delta < 0 then "#f87171" else "#cbd5e1"
            ctx:fillText(string.format("%-9s %2d/%2d (%s%d)", row.name, row.cur, row.base, sign, row.delta), 20, 36 + i * 16)
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Boost/Drain monitor stopped:", reason, "boosted=" .. tostring(boostedCount), "drained=" .. tostring(drainedCount))
    end,
}
