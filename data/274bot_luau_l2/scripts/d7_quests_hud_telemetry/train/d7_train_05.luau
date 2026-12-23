manifest {
    apiVersion = 2,
    name = "Combat Triangle Stat Radar",
    version = "1.0.0",
    author = "combat-hud",
    description = "Visualizes combat skill levels, boosts, and XP with a radial medallion.",
    category = "Telemetry",
    tags = { "stats", "combat", "overlay" },
    settings = {
        runTicks = { type = "number", default = 3, min = 1, max = 12, label = "Ticks to run" },
    },
    capabilities = {},
}

local SKILLS = { "Attack", "Strength", "Defence", "Hitpoints", "Ranged", "Prayer", "Magic" }
local rows: { { name: string, level: number, base: number, xp: number } } = {}
local combatAvg = 0
local ticksSeen = 0

return {
    tick = function(api: Api)
        ticksSeen = api.status.tick()
        rows = {}
        local sum = 0
        for _, sk in ipairs(SKILLS) do
            local s = api.stat(sk)
            if s ~= nil then
                table.insert(rows, { name = sk, level = s.level, base = s.base, xp = s.xp })
                sum += s.base
            end
        end
        combatAvg = if #rows > 0 then math.floor(sum / #rows) else 0
        if ticksSeen >= api.settings.num("runTicks", 3) then
            api.stop("Combat radar sampled, avg=" .. tostring(combatAvg))
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)"
        ctx:fillRect(10, 10, 265, 162)

        local rg = ctx:createRadialGradient(42, 42, 4, 42, 42, 22)
        rg:addColorStop(0, "#fb7185")
        rg:addColorStop(1, "#881337")
        ctx:beginPath()
        ctx:arc(42, 42, 22, 0, math.pi * 2)
        ctx.fillStyle = rg
        ctx:fill()

        ctx.font = "13px sans-serif"
        ctx.fillStyle = "#ffffff"
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx:fillText(tostring(combatAvg), 42, 42)

        ctx.textAlign = "left"
        ctx.textBaseline = "alphabetic"
        ctx.font = "11px sans-serif"
        ctx:fillText("Combat Stat Telemetry", 74, 38)
        ctx.fillStyle = "#94a3b8"
        ctx:fillText("Avg base level across 7 stats", 74, 54)

        for i, r in ipairs(rows) do
            local y = 62 + i * 15
            local pct = math.min(1, r.base / 99)
            ctx.fillStyle = "#1e293b"
            ctx:fillRect(92, y - 9, 120, 9)
            ctx.fillStyle = if r.level >= r.base then "#38bdf8" else "#f97316"
            ctx:fillRect(92, y - 9, math.floor(120 * pct), 9)
            ctx.fillStyle = "#f8fafc"
            ctx:fillText(r.name, 18, y)
            ctx:fillText(string.format("%d/%d", r.level, r.base), 220, y)
        end
    end,
    onStop = function(reason: string)
        api.log("Combat Radar stopped:", reason, "ticks=" .. tostring(ticksSeen))
    end,
}
