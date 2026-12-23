manifest {
    apiVersion = 2,
    name = "Chop and Fletch Hybrid",
    version = "1.0",
    author = "WilderCraft",
    description = "Run a Woodcutting burst and fletch or drop carried logs afterward.",
    category = "Skilling",
    tags = { "woodcutting", "fletching", "hybrid" },
    settings = {
        radius = { type = "number", default = 12, min = 4, max = 30, label = "Chop radius" },
        fletchAfter = { type = "boolean", default = true, label = "Fletch logs with Knife" },
    },
    capabilities = {},
}

local gathered = false

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        if not gathered then
            local res = api.gather.run({
                skill = "Woodcutting",
                woodcuttingResources = { "normal", "oak" },
                targetPreference = "Nearest",
                location = "Start",
                radius = api.settings.num("radius", 12),
                disposition = "Power",
                buyTools = false,
            })
            gathered = true
            api.log("Chop burst finished:", res.kind)
            return
        end
        if api.status.animating() then
            api.wait()
            return
        end
        local logCount = api.inventory.count("Logs")
        local freeSlots = api.inventory.free()
        local wc = api.stat("woodcutting")
        local fl = api.stat("fletching")
        if logCount > 0 then
            if api.settings.bool("fletchAfter", true) and api.inventory.count("Knife") > 0 then
                api.inventory.useOn("Knife", "Logs")
                api.log("Fletched Logs; free:", freeSlots)
            else
                api.interact.heldByName("Logs", "Drop")
                api.log("Dropped Logs; free:", freeSlots)
            end
            api.wait()
        end
        local wcLvl = if wc ~= nil then wc.level else 1
        local flLvl = if fl ~= nil then fl.level else 1
        api.stop(string.format("Hybrid cycle complete (WC %d, Fletch %d)", wcLvl, flLvl))
    end,
}
