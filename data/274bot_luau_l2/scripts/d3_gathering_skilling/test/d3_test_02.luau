manifest {
    apiVersion = 2,
    name = "Karamja Knife Fisher",
    version = "1.0",
    author = "DockSide",
    description = "Power-fish at Karamja dock with Knife tick manipulation and safety food.",
    category = "Gathering",
    tags = { "fishing", "karamja", "power", "knife" },
    settings = {
        baitTarget = { type = "number", default = 200, min = 25, max = 2000, label = "Bait target" },
        eatBelow = { type = "number", default = 25, min = 10, max = 80, label = "Eat below HP" },
    },
    capabilities = {},
}

local fishXp = 0
local caught = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local out = api.gather.run({
            skill = "Fishing",
            fishingMethod = "fishing.saltfish.op1",
            tickMethod = "Knife",
            location = "Custom",
            customTile = { x = 2924, z = 3178, level = 0 },
            radius = 8,
            disposition = "Power",
            baitTarget = api.settings.num("baitTarget", 200),
            coinTarget = 600,
            buyTools = true,
            food = "Lobster",
            foodTarget = 2,
            eatBelow = api.settings.num("eatBelow", 25),
            deathPolicy = "Recover",
            maxDeaths = 2,
        })
        if out.kind == "done" and out.value ~= nil and out.value.counts ~= nil then
            caught = out.value.counts.yielded
            fishXp = out.value.counts.xp
        end
        api.stop("Karamja fishing finished")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(8, 24, 32, 0.78)"
        ctx:fillRect(6, 6, 224, 46)
        ctx.fillStyle = "#5ee0d0"
        ctx.font = "12px sans-serif"
        ctx:fillText("Karamja Knife Fisher", 14, 24)
        ctx.fillStyle = "#ffffff"
        ctx:fillText(string.format("Caught: %d  XP: %d", caught, fishXp), 14, 42)
    end,
}
