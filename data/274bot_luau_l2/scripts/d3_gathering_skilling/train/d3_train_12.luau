manifest {
    apiVersion = 2,
    name = "Anvil Tile Processor",
    version = "1.0",
    author = "ForgeCraft",
    description = "Use Iron ore on an explicit Anvil tile with animation and HP checks.",
    category = "Skilling",
    tags = { "smithing", "anvil", "loc" },
    settings = {
        anvilTile = { type = "tile", default = { x = 3219, z = 3219, level = 0 }, label = "Anvil tile" },
        eatThreshold = { type = "number", default = 60, min = 10, max = 99, label = "Eat Shark below HP" },
        passes = { type = "number", default = 2, min = 1, max = 14, label = "Work passes" },
    },
    capabilities = {},
}

local donePasses = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        if api.status.animating() then
            api.wait()
            return
        end
        if donePasses >= api.settings.num("passes", 2) then
            api.stop("Finished anvil passes: " .. tostring(donePasses))
        end
        local hp = api.stat("hitpoints")
        if hp ~= nil and hp.level < api.settings.num("eatThreshold", 60) and api.inventory.count("Shark") > 0 then
            api.inventory.option("Shark", 1)
            api.wait()
            return
        end
        if api.inventory.count("Iron ore") == 0 then
            api.stop("No Iron ore in backpack")
        end
        local smith = api.stat("smithing")
        local freeSlots = api.inventory.free()
        api.inventory.useOnLoc("Iron ore", "Anvil", { x = 3219, z = 3219, level = 0 })
        donePasses += 1
        api.log("Anvil pass", donePasses, "Smithing:", if smith ~= nil then smith.base else 1, "free:", freeSlots)
        api.wait()
    end,
}
