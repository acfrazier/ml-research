manifest {
    apiVersion = 2,
    name = "Iron Knife Powerminer",
    version = "1.0",
    author = "OreCraft",
    description = "Power-mine nearest iron rocks with Knife tick manipulation.",
    category = "Gathering",
    tags = { "mining", "iron", "power", "tick-manipulation" },
    settings = {
        radius = { type = "number", default = 6, min = 2, max = 20, label = "Rock radius" },
        useKnife = { type = "boolean", default = true, label = "Enable Knife tick method" },
    },
    capabilities = {},
}

local totalYielded = 0
local totalDropped = 0
local totalXp = 0
local statusText = "Idle"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        statusText = "Mining iron"
        local tickMode = if api.settings.bool("useKnife", true) then "Knife" else "Off"
        local res = api.gather.run({
            skill = "Mining",
            miningResources = { "iron" },
            targetPreference = "Nearest",
            tickMethod = tickMode,
            location = "Start",
            radius = api.settings.num("radius", 6),
            disposition = "Power",
            buyTools = false,
        })
        if res.kind == "done" and res.value ~= nil and res.value.counts ~= nil then
            totalYielded += res.value.counts.yielded
            totalDropped += res.value.counts.dropped
            totalXp += res.value.counts.xp
            statusText = "Finished (" .. res.value["end"] .. ")"
        else
            statusText = "Halted: " .. res.kind
        end
        api.stop(statusText)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 22, 28, 0.78)"
        ctx:fillRect(8, 8, 230, 56)
        ctx.fillStyle = "#f0c060"
        ctx.font = "12px sans-serif"
        ctx:fillText("Iron Powerminer: " .. statusText, 16, 26)
        ctx.fillStyle = "#e4e8ee"
        ctx:fillText(string.format("Ore: %d  Dropped: %d  XP: %d", totalYielded, totalDropped, totalXp), 16, 48)
    end,
}
