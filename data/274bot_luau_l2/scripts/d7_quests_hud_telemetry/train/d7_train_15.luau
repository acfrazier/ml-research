manifest {
    apiVersion = 2,
    name = "Account Total Level Banner",
    version = "1.0.0",
    author = "banner-ui",
    description = "Computes total level and total XP across 18 skills and paints a centered ribbon.",
    category = "Telemetry",
    tags = { "stats", "totals", "banner" },
    settings = {
        holdTicks = { type = "number", default = 3, min = 1, max = 10, label = "Display ticks" },
    },
    capabilities = {},
}

local ALL_SKILLS = {
    "Attack", "Defence", "Strength", "Hitpoints", "Ranged", "Prayer",
    "Magic", "Cooking", "Woodcutting", "Fletching", "Fishing", "Firemaking",
    "Crafting", "Smithing", "Mining", "Herblore", "Agility", "Thieving",
}

local totalLevel = 0
local totalXp = 0
local player = "unknown"
local curTick = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        curTick = api.status.tick()
        player = api.status.name() or "player"
        totalLevel = 0
        totalXp = 0
        for _, sk in ipairs(ALL_SKILLS) do
            local s = api.stat(sk)
            if s ~= nil then
                totalLevel += s.base
                totalXp += s.xp
            end
        end
        if curTick >= api.settings.num("holdTicks", 3) then
            api.stop("Totals recorded")
        end
    end,
    onPaint = function(ctx: PaintContext)
        local text = string.format("%s | Total Lvl %d | Total XP %d | t=%d", player, totalLevel, totalXp, curTick)
        ctx.font = "12px sans-serif"
        local ok, m = pcall(function() return ctx:measureText(text) end)
        local tw = if ok and m ~= nil then m.width else #text * 7
        local width = math.max(260, tw + 32)
        local x0 = math.floor((765 - width) / 2)

        ctx:save()
        ctx.shadowColor = "rgba(0, 0, 0, 0.75)"
        ctx.shadowBlur = 8
        ctx.shadowOffsetY = 2
        local ribbon = ctx:createLinearGradient(x0, 8, x0 + width, 8)
        ribbon:addColorStop(0, "#1e3a8a")
        ribbon:addColorStop(0.5, "#312e81")
        ribbon:addColorStop(1, "#1e3a8a")
        ctx.fillStyle = ribbon
        ctx:fillRect(x0, 8, width, 26)
        ctx:restore()

        ctx.fillStyle = "#f8fafc"
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx:fillText(text, 382, 21)
    end,
    onStop = function(reason: string)
        api.log("Totals Banner stopped:", reason, "totalLvl=" .. tostring(totalLevel), "totalXp=" .. tostring(totalXp))
    end,
}
